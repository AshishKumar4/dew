"""Kimi Delta Attention against Transformers' published rules and their JAX transcription.

`oracle_chunk` is `chunk_kimi_delta_attention` (modeling_glm5_next.py:482-578)
transcribed into JAX at any precision, the sequential row correction loop
included, and `oracle_recurrent` is `recurrent_kimi_delta_attention`
(modeling_glm5_next.py:428-478), both in tools/kda_reference.py; `oracle_layer`
composes `Glm5NextTextLinearAttention.forward` (modeling_glm5_next.py:628-733)
over them with the forget gate (319-335) and the gated norm (346-358).
tools/kda_reference.py also executes the pinned upstream torch functions on CPU
over check 1's seeds, in float32 and float64, and records each rule's outputs
and gradients; the transcription in float64 is the truth the recording is held
to. Every output and gradient is on par with the upstream rules' or the
transcription's at float32 from the float64 transcription, over drawn operands
and inputs (check 1, tests/reference_error.py); a per-head scalar decay in
place of the per-dimension one moves the layer by 1.06.
"""

import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from certified import assert_certified
from forks_support import LAYOUTS, assert_forks_as_own_rows
from generation_support import lowers
from model_support import as_stepped, decode_through
from reference_error import (
    assert_as_exact,
    assert_computes_the_oracle,
    chain_roundings,
    declared_seeds,
    indexed_recording,
    recording,
    widened,
    with_gradients,
)

from dew.nn.inputs import MixerCall
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels import generation
from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule, recurrent_delta_rule
from dew.nn.kernels.templates import report
from dew.nn.precision import l2norm as jax_l2norm
from tools.kda_reference import (
    RECORDED,
    oracle_chunk,
    oracle_recurrent,
    oracle_rule,
    rule_gradients,
    rule_inputs,
)

B, S, H, D, E, K = 2, 7, 2, 4, 8, 4  # batch, tokens, heads, head dim, model width, conv kernel
SEEDS = {'chunk oracle': 64, 'recurrent oracle': 64, 'safe_gate layer': 32, 'softplus layer': 8,
         'layer gradients': 8, 'decode': 32, 'padded rows': 64}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""
ROWS = 64
"""A layer draw's rows: one layer's few outputs a draw leave its error to a handful of values."""
GROUPS = 32
"""The batches a gradient draw holds, each a gradient of its own."""


def oracle_layer(x, p, lower_bound, eps, rule):
    """`Glm5NextTextLinearAttention.forward` in JAX at `x`'s dtype over `rule`, its heads and head
    width those of `p`."""
    batch, length, _ = x.shape
    H, D = p["A_log"].shape[-1], p["o_norm"].shape[-1]
    mixed = jnp.concatenate([x @ p["q_proj"], x @ p["k_proj"], x @ p["v_proj"]], axis=-1)
    taps = jnp.concatenate([p[name][:, 0, :] for name in ("q_conv1d", "k_conv1d", "v_conv1d")])
    padded = jnp.pad(jnp.swapaxes(mixed, 1, 2), ((0, 0), (0, 0), (K - 1, 0)))
    conv = sum(padded[:, :, k:k + length] * taps[None, :, k, None] for k in range(K))
    conv = conv / (1 + jnp.exp(-conv))  # silu, the conv activation (hidden_act)
    q, k, v = (part.reshape(batch, length, H, D) for part in jnp.split(jnp.swapaxes(conv, 1, 2), 3, axis=-1))
    gate = ((x @ p["f_a_proj"]) @ p["f_b_proj"] + p["dt_bias"]).reshape(batch, length, H, D)
    rate = jnp.exp(p["A_log"])[None, None, :, None]
    if lower_bound is not None:
        g = lower_bound / (1 + jnp.exp(-(rate * gate)))
    else:
        g = -rate * jnp.where(gate > 20.0, gate, jnp.log(1.0 + jnp.exp(jnp.minimum(gate, 20.0))))
    beta = 1 / (1 + jnp.exp(-(x @ p["b_proj"])))
    core, _ = rule(q, k, v, g, beta, jnp.zeros((batch, H, D, D), x.dtype))
    out_gate = ((x @ p["g_a_proj"]) @ p["g_b_proj"]).reshape(batch, length, H, D)
    normed = core / jnp.sqrt(jnp.mean(core * core, axis=-1, keepdims=True) + eps) * p["o_norm"]
    normed = normed / (1 + jnp.exp(-out_gate))
    return normed.reshape(batch, length, H * D) @ p["o_proj"]


def oracle_forward(x, p, *, eps):
    """`oracle_layer`'s output with the safe gate over the chunked transcription: the forward whose
    gradients the gradient sites hold (`with_gradients`)."""
    return oracle_layer(x, p, -5.0, eps, partial(oracle_chunk, chunk_size=4))


def oracle_params(variables) -> dict:
    """The layer's parameters as `oracle_layer` takes them, at their own dtype."""
    return {name: (leaf["kernel"] if "kernel" in leaf else leaf["weight"]) if isinstance(leaf, dict) else leaf
            for name, leaf in variables["params"].items()}


def operands(seed: int):
    """A seed's float32 rule operands: decays below zero, gates in (0, 1), a nonzero initial state."""
    rng = np.random.RandomState(seed)
    q, k, v = (rng.randn(B, S, H, D) for _ in range(3))
    g = -np.abs(rng.randn(B, S, H, D)) * 0.7
    beta = 1 / (1 + np.exp(-rng.randn(B, S, H)))
    state = rng.randn(B, H, D, D) * 0.3
    return tuple(np.asarray(x, np.float32) for x in (q, k, v, g, beta, state))


def dew_rule(rule: str):
    """Dew's `rule` as the oracle's signature takes it, its queries and keys normalized first as
    the layer normalizes them."""
    def run(q, k, v, g, beta, state):
        q, k = jax_l2norm(q), jax_l2norm(k)
        if rule == "chunk":
            return chunk_gated_delta_rule(q, k, v, g, beta, state, chunk_size=4)
        return recurrent_delta_rule(q, k, v, g, beta, state)
    return run


@pytest.mark.parametrize("rule", ["chunk", "recurrent"])
def test_the_rule_and_all_operand_gradients_match_the_executed_torch_reference(rule):
    """Each rule's output, final state and six operand gradients on par with the published torch
    rule's in float32 from its float64 run, recorded over the declared seeds (tools/kda_reference.py),
    the truth the JAX transcription in float64, held to the recording's sketch."""
    label = f"{rule} rule"
    seeds = declared_seeds(RECORDED)[label]
    draw, recorded, truth = indexed_recording(recording(RECORDED), label, seeds, inputs_of=rule_inputs,
                                              truth_fn=jax.jit(partial(rule_gradients, oracle_rule(rule))))
    dew = jax.jit(partial(rule_gradients, dew_rule(rule)))
    assert_as_exact(lambda index, inputs: dew(inputs), recorded, draw, label, seeds=seeds, truth_fn=truth)


def test_the_chunked_rule_matches_the_oracle_across_chunks_with_a_carried_state():
    """Two chunks of four with three tokens of padding and a nonzero
    initial state, so the inter-chunk write, the padding and the carried
    memory all take part: on par with the transcription from its float64
    evaluation over drawn operands (check 1)."""
    oracle = jax.jit(partial(oracle_chunk, chunk_size=4))
    assert_as_exact(jax.jit(dew_rule("chunk")), oracle, operands, "chunk oracle", seeds=SEEDS['chunk oracle'])
    # The transcriptions compute at their operands' dtype, float32 ones in float32 whatever x64 says.
    with jax.enable_x64(new_val=True):
        for rule in (oracle, oracle_recurrent):
            assert {value.dtype for value in rule(*operands(0))} == {np.dtype(np.float32)}


def test_the_recurrent_rule_matches_the_oracle_and_the_chunked_rule():
    """The recurrent rule on par with the recurrent transcription from its float64 evaluation over
    drawn operands (check 1); the chunked rule is held to the chunked one, the two transcriptions
    one function."""
    assert_as_exact(jax.jit(dew_rule("recurrent")), jax.jit(oracle_recurrent), operands, "recurrent oracle",
                    seeds=SEEDS['recurrent oracle'])


def layer_and_params(lower_bound, seed=3, *, E=E, H=H, D=D, eps=1e-5):
    """The layer of width `E`, `H` heads of `D` and the gated norm's `eps`, its parameters drawn from
    `seed` and its float32 variables."""
    module = KimiDeltaAttention(emb_features=E, num_heads=H, head_dim=D, conv_kernel=K,
                                lower_bound=lower_bound, chunk_size=4, norm_eps=eps)
    rng = np.random.RandomState(seed)
    def dense(rows, cols):
        return rng.randn(rows, cols) / np.sqrt(rows)
    params = {
        "q_proj": dense(E, H * D), "k_proj": dense(E, H * D), "v_proj": dense(E, H * D),
        **{name: rng.randn(H * D, 1, K) * 0.5 for name in ("q_conv1d", "k_conv1d", "v_conv1d")},
        "f_a_proj": dense(E, D), "f_b_proj": dense(D, H * D) * 3,
        "dt_bias": rng.randn(H * D) * 0.5, "A_log": rng.randn(H) * 0.3,
        "b_proj": dense(E, H), "g_a_proj": dense(E, D), "g_b_proj": dense(D, H * D) * 2,
        "o_norm": 1 + rng.randn(D) * 0.2, "o_proj": dense(H * D, E),
    }
    return module, params, variables_of(jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float32), params))


def variables_of(p: dict) -> dict:
    """The layer's variables holding `oracle_layer`'s parameters `p`, as they are."""
    return {"params": {
        **{name: {"kernel": p[name]} for name in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj",
                                                  "b_proj", "g_a_proj", "g_b_proj", "o_proj")},
        **{name: {"weight": p[name]} for name in ("q_conv1d", "k_conv1d", "v_conv1d")},
        "dt_bias": p["dt_bias"], "A_log": p["A_log"], "o_norm": {"weight": p["o_norm"]},
    }}


@pytest.mark.parametrize("lower_bound", [-5.0, None], ids=["safe_gate", "softplus"])
def test_the_layer_matches_the_oracle_in_both_forget_gate_forms(lower_bound):
    """The layer on par with `oracle_layer` over the chunked transcription from its float64
    evaluation over drawn inputs (check 1), on the layer's own float32 parameters."""
    module, _, variables = layer_and_params(lower_bound)
    layer = jax.jit(module.apply)
    oracle = jax.jit(lambda x, p: oracle_layer(x, p, lower_bound, 1e-5, partial(oracle_chunk, chunk_size=4)))
    params = oracle_params(variables)

    def draw(seed):
        return (np.random.RandomState(seed).randn(ROWS, S, E).astype(np.float32), params)

    label = f"{'safe_gate' if lower_bound is not None else 'softplus'} layer"
    assert_as_exact(lambda x, p: layer(variables, x), oracle, draw, label, seeds=SEEDS[label])
    x = jnp.ones((B, S, E), jnp.float32)
    assert module.init(jax.random.key(0), x)["params"].keys() == variables["params"].keys()


def test_the_layer_gradients_match_the_oracle():
    """Into the input and every parameter, through the conv, the forget
    gate, the chunked rule across a chunk boundary and the gated norm: on
    par with the transcription's gradients from their float64 evaluation
    over drawn inputs and cotangents (check 1)."""
    # Four heads of eight on a width of sixteen, and a gated norm of eps 1e-2: through the norm of a near
    # zero row, a gradient's error grows as the row's inverse square, a tail no count of seeds resolves,
    # and rows of eight values come near zero far more rarely than rows of four.
    wide = {"E": 16, "H": 4, "D": 8, "eps": 1e-2}
    module, _, _ = layer_and_params(-5.0, **wide)

    @jax.jit
    @jax.vmap
    def ours(x, p, cotangent):
        _, grad_params, grad_x = with_gradients(module.apply)(variables_of(p), x, cotangent)
        return {"x": grad_x, **oracle_params(grad_params)}

    @jax.jit
    @jax.vmap
    def theirs(x, p, cotangent):
        _, grad_x, grad_p = with_gradients(partial(oracle_forward, eps=1e-2))(x, p, cotangent)
        return {"x": grad_x, **grad_p}

    params = oracle_params(layer_and_params(-5.0, **wide)[2])
    stacked = jax.tree.map(lambda leaf: np.broadcast_to(leaf, (GROUPS, *leaf.shape)), params)

    def draw(seed):
        # GROUPS batches a draw, each its own inputs and cotangent, each gradient a row of its own.
        x, cotangent = np.random.RandomState(seed).randn(2, GROUPS, 16, S, wide["E"]).astype(np.float32)
        return x, stacked, cotangent

    assert_as_exact(ours, theirs, draw, "layer gradients", seeds=SEEDS['layer gradients'])


CERTIFIED_SEEDS = 2
"""The draws the default eps gradients are certified on (check 2): each a whole layer's backward, one
primitive at a time."""


def default_eps_draw(seed):
    """A default eps gradient site's draw: the layer's input and its output's cotangent, from `seed` and
    the next."""
    return (jnp.asarray(np.random.RandomState(seed).randn(B, S, E), jnp.float32),
            jnp.asarray(np.random.RandomState(seed + 1).randn(B, S, E), jnp.float32))


def test_default_eps_gradients_compute_the_transcriptions():
    """At the gated norm's own eps 1e-5 (ledger row 1348), the layer's gradients in float64 are the
    transcription's float64 gradients (its autodiff, where central differences were) within the
    float64 rounding of the layer's own backward (the oracle rule, `assert_computes_the_oracle`, its
    roundings counted on that program): the function Dew differentiates is the transcription's, which
    check 2 then holds Dew's float32 program to, element by element."""
    module, _, variables = layer_and_params(-5.0)
    for seed in (4, 6):
        x, cotangent = default_eps_draw(seed)
        with jax.enable_x64(new_val=True):
            wide = widened((variables, x, cotangent))
            backward = with_gradients(module.apply)
            _, grad_params, grad_x = backward(*wide)
            roundings = chain_roundings(jax.make_jaxpr(backward)(*wide))
            _, wanted_x, wanted = with_gradients(partial(oracle_forward, eps=1e-5))(
                *widened((x, oracle_params(variables), cotangent)))
        ours, wanted = {"x": grad_x, **oracle_params(grad_params)}, {"x": wanted_x, **wanted}
        for name, value in ours.items():
            assert_computes_the_oracle(np.asarray(value), np.asarray(wanted[name]),
                                       f"the {name} gradient at eps 1e-5, seed {seed}", roundings=roundings)


def test_default_eps_gradients_certify_element_by_element(monkeypatch):
    """At the gated norm's own eps 1e-5 (ledger row 1348) a gradient through the norm of a near-zero row
    errs as the row's inverse square, a tail check 1 cannot resolve within 512 seeds, so the layer's
    gradients there are certified instead: the layer's backward run one primitive at a time, every
    element of every operation within its own operation's certified bound (check 2), whatever a row's
    norm, on the draws whose float64 gradients compute the transcription's
    (`test_default_eps_gradients_compute_the_transcriptions`). The program certified is the library's
    own, which every platform runs: without the test lane's wide CPU arithmetic
    (`precision.WIDE_CPU_ARITHMETIC`), each of its float32 sums certified as the sum it is. Check 1
    holds the gradients at eps 1e-2 (`test_the_layer_gradients_match_the_oracle`)."""
    from dew.nn import precision

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    module, _, variables = layer_and_params(-5.0)

    def draw(seed):
        return (variables, *default_eps_draw(2 * seed + 4))

    assert_certified(with_gradients(module.apply), draw, "KDA's gradients at eps 1e-5", seeds=CERTIFIED_SEEDS)


def test_prefill_then_token_steps_reproduce_the_parallel_layer():
    """The decode cache: a prefill of three tokens, then one token at a time
    through the conv and recurrent states, on par with the layer's passes,
    each step's at the width it reads (`as_stepped`), from the transcription's
    float64 evaluation over the whole sequence and drawn inputs (check 1); the
    allocation call leaves no state behind."""
    module, _, variables = layer_and_params(-5.0)
    params = oracle_params(variables)

    def draw(seed):
        return (np.random.RandomState(seed).randn(ROWS, S, E).astype(np.float32),)

    _, allocated, _ = decode_through(module, variables, jnp.asarray(draw(0)[0]), prefill=3)
    assert not np.asarray(allocated["recurrent_state"]).any()
    assert_as_exact(lambda x: decode_through(module, variables, x, prefill=3)[0], jax.jit(
        lambda x: as_stepped(lambda held: module.apply(variables, held), x, 3)), draw, "decode",
        seeds=SEEDS['decode'],
        truth_fn=lambda x: oracle_layer(x, jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), params),
                                        -5.0, 1e-5, partial(oracle_chunk, chunk_size=4)))


def test_padded_rows_preserve_the_memory_and_the_history():
    """A padded slot writes nothing: the layer over a packed row with a gap
    is on par, on the real tokens, with the layer over the same tokens
    contiguous, from the transcription's float64 evaluation over drawn
    inputs (check 1)."""
    from dew.batch import coordinates
    from dew.nn.inputs import AttentionMetadata

    module, _, variables = layer_and_params(-5.0)
    params = oracle_params(variables)
    valid = jnp.tile(jnp.array([[True, True, False, True, True, False]]), (ROWS, 1))
    real = jnp.array([0, 1, 3, 4])

    def draw(seed):
        return (np.random.RandomState(seed).randn(ROWS, 6, E).astype(np.float32),)

    def gapped(x):
        out = module.apply(variables, x, MixerCall(AttentionMetadata(coordinates=coordinates(valid=valid))))
        return out[:, real]

    assert_as_exact(jax.jit(gapped), jax.jit(lambda x: module.apply(variables, x[:, real])), draw,
                    "padded rows", seeds=SEEDS['padded rows'],
                    truth_fn=lambda x: oracle_layer(x[:, real], jax.tree.map(
                        lambda leaf: jnp.asarray(leaf, jnp.float64), params), -5.0, 1e-5,
                        partial(oracle_chunk, chunk_size=4)))


def test_an_idle_rows_rate_gradient_is_zero_whatever_its_rate():
    """The layer over rows every token of which is padded (`valid`, a runtime mask), its rate `A_log` 100:
    its loss's gradient by `A_log` exactly zero, a padded token's forget gate formed from zeros (`_decay`),
    where `exp(100)`'s overflow met the padding's zero cotangent as NaN (train 1474's review)."""
    from dew.batch import coordinates
    from dew.nn.inputs import AttentionMetadata

    module, _, variables = layer_and_params(-5.0)
    params = dict(variables['params'], A_log=jnp.full_like(variables['params']['A_log'], 100.0))
    x = jnp.asarray(np.random.RandomState(1474).randn(2, 6, E), jnp.float32)

    def loss(params, valid):
        call = MixerCall(AttentionMetadata(coordinates=coordinates(valid=valid)))
        return jnp.sum(module.apply({**variables, 'params': params}, x, call))

    found = jax.jit(jax.grad(loss))(params, jnp.zeros((2, 6), bool))
    np.testing.assert_array_equal(np.asarray(found['A_log']), np.zeros_like(np.asarray(found['A_log'])))


FORKED_GRADIENT_SEEDS = {"permuted": 64, "one token each": 256, "tree": 64}
"""Check 1's declared seeds for Kimi delta attention's gradients over forks by layout (`forks_support`), sized
by `seeds_for` on armada."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_memory_and_history_as_their_own_rows_do(layout):
    """Kimi delta attention over forks (`dew.batch.Forks`) gives each document's tokens, and the gradients
    through them, what its own row of its ancestors and itself gives (check 1; `forks_support`)."""
    module, _, variables = layer_and_params(-5.0)
    assert_forks_as_own_rows(module, variables, E, layout, "Kimi delta attention",
                             gradient_seeds=FORKED_GRADIENT_SEEDS[layout])


def test_a_decode_token_on_the_fused_step_is_the_layers_own():
    """A Kimi delta attention layer's decode tokens through the recurrence's fused step (the decode kernel
    named 'fused', interpreted on a CPU, its conv, gates and update in one launch), on par (check 1) with the
    layer's own unfused tokens, from the float64 layer's: the decode matrix's cell on a CPU
    (`delta_decode_matrix.on_par`)."""
    import delta_decode_matrix

    delta_decode_matrix.on_par(('sm90', 'kimi delta attention', 'fused', 'float32'))



@pytest.mark.check1_shards(seeds=40, per_task=8)
def test_an_unbounded_steep_decay_keeps_the_mild_pairs_after_it_interpreted():
    """Kimi delta attention without a decay bound (`KimiDeltaAttention(lower_bound=None)`, Kimi Linear's
    config) in bf16 on the recurrence template under the run's fast forms, interpreted, a key dimension's log
    decay of -2^26 at a token and mild ones (about -1) after it: its output, final memory and every operand's
    gradient, the steep token's log decay's among them (the clamp's, zero), on par from float64 (check 1)
    with fla's on the same draw, its steep decay -200 (as zero a decay in fp32 and in float64; at -2^26
    fla's one fp32 cumulative sum rounds the mild decays after it away). Its prefix is its rounded sum
    alone, its decays clamped where every pair across a token decays to zero (`mainloop.LOG2_DECAY_FLOOR`).
    Unclamped, the rounded prefix put -2^26 and a later -1 at one fp32 value, that pair's decay one where it
    is exp(-1) (row 12067). An fp32 call keeps the compensated pair (`mainloop.prefix_limbs`), whose fast
    forms' reference is recorded fla-core (`fla_sites`): fla's port interpreted holds IEEE fp32, 50 to 85
    times tighter than either's TF32 (jsf-kdaplus3)."""
    from test_recurrence_chunk import chunk_on, formed, token_by_token

    from dew.nn.kernels import recurrence
    from dew.nn.kernels.recurrence_chunk import Chunk

    width, length = 16, 80
    hooks = recurrence.Hooks(decay='vector', scale=width ** -0.5, write_bound=1.0, unit_queries=True)

    def draw(seed):
        rng = np.random.default_rng([12067, seed])
        g = -rng.uniform(0.5, 1.5, (1, length, 1, width))
        # The steep token inside a chunk, mild tokens after it in the same chunk and the next.
        g[0, int(rng.integers(2, 48))] = -2.0 ** 26
        shape = (1, length, 1, width)
        query, key = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in rng.normal(size=(2, *shape)))
        query, key, value = (np.asarray(x, jnp.bfloat16) for x in (query, key, rng.normal(size=shape)))
        gate = np.asarray(1 / (1 + np.exp(-rng.normal(size=(1, length, 1)))), jnp.bfloat16)
        operands = Chunk(query, key, value, state=np.zeros((1, 1, width, width), np.float32),
                         log_decay=np.asarray(g, np.float32), beta=gate)
        return operands, (np.asarray(rng.normal(size=shape), jnp.bfloat16),
                          np.asarray(rng.normal(size=(1, 1, width, width)), np.float32))

    def floored(operands):
        return dataclasses.replace(operands, log_decay=jnp.maximum(operands.log_decay, -200.0))

    mosaic = formed('fast', partial(chunk_on, 'mosaic_gpu', hooks))
    fla = partial(chunk_on, 'fla', hooks)
    label = "kimi delta attention's unbounded steep then mild decays"
    assert_as_exact(jax.jit(with_gradients(mosaic)), jax.jit(with_gradients(lambda o: fla(floored(o)))), draw,
                    label, seeds=8, truth_fn=jax.jit(with_gradients(partial(token_by_token, hooks))))


def test_the_decay_clamps_derivative_is_its_forwards_at_and_around_the_fp32_floor():
    """The template's log decay clamp (`mainloop.clamped`) and the derivative its backward applies
    (`mainloop.clamped_gradient`) at fp32 values about its floor: the derivative is the forward's
    (`jax.grad` of the clamp) at every one, the floor's among them (a decay there kept, its gradient passed),
    and zero below, where the clamp moves the decay (row 12104)."""
    from dew.nn.kernels.templates.recurrence import mainloop

    floor = np.float32(mainloop.DECAY_FLOOR)
    below, above = np.nextafter(floor, np.float32(-np.inf)), np.nextafter(floor, np.float32(0))
    points = jnp.asarray([2 * floor, below, floor, above, floor / 2], jnp.float32)
    assert np.array_equal(mainloop.clamped(points), jnp.maximum(points, floor))
    passed = np.asarray(mainloop.clamped_gradient(points, jnp.ones_like(points)))
    assert np.array_equal(passed, [0.0, 0.0, 1.0, 1.0, 1.0]), passed
    for at, point in enumerate(points):
        assert passed[at] == jax.grad(mainloop.clamped)(point), (point, passed[at])


def test_a_kimi_decays_gradient_of_a_small_cross_term_is_exact_interpreted():
    """Kimi delta attention's own pairs' log decay gradient on the recurrence template, interpreted, over
    two bf16 tokens of unit-basis keys `e0` (scale one, a zero memory and decays): the first writing `e0`
    under a gate of 2^-k (k drawn from 20 to 40), the second reading with `e0` and writing `e0` under a gate
    of one, a cotangent of one power of two on its output's first entry alone. The second token's write
    erases what the first left, so its decay's gradient is exactly zero and every log decay's gradient
    float64's exactly (powers of two throughout), which check 1 holds against the recurrence a token at a
    time: a token's own
    scores pair taken out of the decay's terms after they were summed in fp32 lost the cross term's 2^-k
    with it (base review 29b07fb60 F1, row 7906; restored beside the faint cross site's recording, row
    9073)."""
    from test_recurrence_chunk import chunk_on, token_by_token

    from dew.nn.kernels import recurrence
    from dew.nn.kernels.recurrence_chunk import Chunk

    hooks = recurrence.Hooks(decay='vector', scale=1.0)
    width = 16

    def draw(seed):
        rng = np.random.default_rng([9073, seed])
        basis = np.zeros((1, 2, 1, width), np.float32)
        basis[..., 0] = 1.0
        query = basis.copy()
        query[0, 0] = 0.0
        gates = jnp.asarray([[[2.0 ** -int(rng.integers(20, 41))], [1.0]]], jnp.float32)
        operands = Chunk(jnp.asarray(query, jnp.bfloat16), jnp.asarray(basis, jnp.bfloat16),
                         jnp.asarray(basis, jnp.bfloat16), state=jnp.zeros((1, 1, width, width), jnp.float32),
                         log_decay=jnp.zeros((1, 2, 1, width), jnp.float32), beta=gates)
        # The output's cotangent in its dtype (the operands' bf16), the final memory's in fp32.
        read = jnp.zeros((1, 2, 1, width), jnp.bfloat16).at[0, 1, 0, 0].set(2.0 ** -int(rng.integers(0, 8)))
        return operands, (read, jnp.zeros((1, 1, width, width), jnp.float32))

    def decays_gradient(run):
        # The log decays' gradient alone: the template's corrected values in its fast forms' bf16 leave
        # its final memory 1 + 2^-k where the recurrence's is one, which this cell does not hold.
        def gradient(operands, seeded):
            return with_gradients(lambda o: run(hooks, o))(operands, seeded)[1].log_decay
        return jax.jit(gradient)

    assert_as_exact(decays_gradient(partial(chunk_on, 'mosaic_gpu')), decays_gradient(token_by_token), draw,
                    "kimi delta attention's small cross term's decay gradient", seeds=8)


@lowers('sm80')
@pytest.mark.skipif(jax.default_backend() != 'cpu',
                    reason="its routes are the model's: natively ptxas's spills step the fp32 backward "
                           "down to fla's port (row 6860's gap)")
@pytest.mark.parametrize('product', ['forward', 'training'])
def test_a_fast_fp32_kimi_call_lowers_on_the_template_for_an_ampere_gpu(product):
    """Kimi delta attention's fp32 forward and training under the fast forms (TF32's products), as its
    selector routes them to the template on an Ampere GPU, lowered compile-only: Mosaic GPU synthesized no
    shared-memory transfer for the intra walk's 128-byte swizzled fp32 streams, so the template it routed to
    raised at lowering (row 12647); and its scores' one fp32 part and its system, two sums of one shape and
    dtype, its own pairs write in place as one stacked ref (`chunk_forward._paired`), where two refs of one
    shape and dtype were refused at the launch's trace (`mosaic.checked`, row 3180). The routes asserted the
    template's, so a fallback to another kernel hides no launch that does not lower. A consumer Blackwell,
    mma.sync's issuer too (`mosaic_sm80.MmaIssuer`, which the streams' rule reads), takes fla's port for this
    call, its template refusing it for its resources (row 12681). Its routes are its model's: on a CPU, in a
    refusal scope of its own (`report.refusals`), where another test's compile-only spill stepped it down;
    on an A100 itself ptxas spills the fp32 backward within its own trace and its route is {mosaic_gpu, fla}
    even in that scope (M-JS-296c at 39d36b7ef; M-JS-276 and M-JS-279 at 4de55cfdb and 0fd97d046), the
    model admitting what ptxas spills, row 6860's gap, so it runs where the model alone decides."""
    rows, length, heads, width = 1, 128, 2, 64
    operands = ([jax.ShapeDtypeStruct((rows, length, heads, width), jnp.float32)] * 4
                + [jax.ShapeDtypeStruct((rows, length, heads), jnp.float32)])

    def forward(query, key, value, g, beta):
        return chunk_gated_delta_rule(query, key, value, g, beta)[0]

    def training(*given):
        return jax.grad(lambda *given: jnp.sum(forward(*given)), argnums=(0, 1, 2, 3, 4))(*given)

    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), 'sm80')
    # The default product precision the fast forms round at (the suite's lanes configure 'highest').
    with (report.refusals(), generation.assumed('sm80'), jax.sharding.use_abstract_mesh(mesh),
          generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')),
          jax.default_matmul_precision('default'), generation.routes() as found):
        traced = jax.jit(forward if product == 'forward' else training).trace(*operands)
        traced.lower(lowering_platforms=("cuda",))
    # On the template, so a fallback to the portable math cannot hide a launch that does not lower.
    assert {route.kernel for route in found} == {'mosaic_gpu'}, found
