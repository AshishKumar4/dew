"""The causal transformer decoder: causality, the KV cache, and the kernel paths.

Two properties carry the whole language model: a position never sees the
future, and decoding one token at a time against the KV cache gives the same
logits as one forward pass over the finished sequence. Everything else here
guards the config surface the HF decoders need (grouped-query heads, sliding
layers, the Gemma flags) and the param tree the interop map renames. Where
two ways of computing the model agree, they are on par from the model's
float64 run over drawn weights and tokens (check 1, tests/reference_error.py),
or bitwise where they are one computation; a change that must move the
logits moves at least one bit of them.
"""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from flax import linen as nn
from model_support import (
    TINY_DECODER,
    as_stepped,
    attending,
    decode_logits,
    decode_steps,
    decode_with,
    model_draw,
)
from reference_error import as_given, assert_as_exact, torch_with_gradients, with_gradients, without_ynn

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels.generation import chosen
from dew.nn.kernels.selection import KernelRefused
from dew.nn.kernels.templates.attention import dropout_keep, dropout_seed
from dew.nn.mixers import AttentionMixer
from dew.nn.precision import FP32_SUMS

VOCAB = 37
SEQ = 12


def tiny(**overrides):
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, **overrides})


def tokens(rng, batch=2, length=SEQ):
    return jax.random.randint(rng, (batch, length), 0, VOCAB)


SEEDS = {'decode': 16, 'kernels': 16, 'window kernels': 8, 'softcap': 32, 'routed softcap': 64,
         'grouped': 32, 'sliding decode': 16, 'hybrid decode': 512, 'sandwich': 8, 'packed alone': 16,
         'metadata': 128, 'packed kernels': 16, 'bf16 head': 8, 'strict head': 8, 'norm gradient': 8,
         'xsa': 32, 'xsa decode': 8, 'grouped decode': 32, 'cached prefill': 8, 'gpu kernels': 16,
         'right padded': 16, 'rotary': 8, 'old record': 512,
         'learned hybrid decode': 8, 'layouts': 8, 'one document a row': 16}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada, and the GPU
sites on an A100): the most any of a site's cases took."""


def drawn(model, batch=2, length=SEQ):
    """Check 1's draw for `model`: a seed's variables and `[batch, length]` tokens."""
    return model_draw(model, (batch, length), VOCAB)


def float64(model):
    """`model` in float64 on the reference kernel, which keeps float64 where a fused one narrows."""
    return model.clone(dtype=jnp.float64)


def applied(model, **call):
    """`model`'s logits as a function of its variables and tokens, compiled."""
    return jax.jit(lambda params, ids: model.apply(params, ids, **call))


RECORDS_A_DRAW = 16
"""The old decoder records a draw of the old record's check 1 holds
(`test_old_decoder_record_keeps_zero_dropout_and_computes_its_export`)."""


@attending("reference")
def test_old_decoder_record_keeps_zero_dropout_and_computes_its_export():
    """A decoder record from before dropout builds with every rate zero and computes what its
    serialized pre-dropout forward and gradient compute: the export run as serialized is check 1's
    reference, and the same pre-dropout program exported in float64 from the same source its truth,
    over drawn weights of the export's tree and drawn ids (the two are different programs, which no
    bits bind). A draw is RECORDS_A_DRAW such records: the export takes its fixture's two rows of four
    tokens alone, and over one record a norm's 8 scales spread their ratio past what 512 seeds
    resolve (0.14 to 11 over 64 draws), where Dew's pooled ratio is 0.72 to 1.04 at every leaf."""
    from flax.traverse_util import unflatten_dict
    from jax import export

    from dew.registry import ModelConfig
    from tools.generate_decoder_dropout_fixture import forward_and_gradient

    config = {"vocab_size": 17, "emb_features": 8, "num_layers": 1, "num_heads": 2,
                  "mlp_features": 16, "max_seq_len": 8}
    model = ModelConfig(
        functools.partial(CausalTransformer, **{**config, "dtype": "float32",
                                              "precision": "highest"})).build()
    assert model.embedding_dropout_rate == model.attention_dropout_rate == 0
    directory = Path(__file__).with_name("fixtures")
    held = np.load(directory / "decoder-default-dropout.npz")
    before, wide = (export.deserialize((directory / f"decoder-default-dropout{suffix}.jaxexport")
                                       .read_bytes()) for suffix in ("", "-float64"))
    cpu = jax.devices("cpu")[0]
    params = unflatten_dict({tuple(name.split("/")[1:]): np.asarray(leaf)
                             for name, leaf in held.items() if name.startswith("params/")})
    with jax.default_device(cpu):
        assert jax.tree.structure(jax.jit(forward_and_gradient(model))(params, held["ids"])) == \
            jax.tree.structure(before.call(params, held["ids"]))
    # The two arms are two Dew programs, compiled alike (testing.md: both without YNNPACK's fusions).
    current, exported = without_ynn(forward_and_gradient(model)), without_ynn(before.call)

    initialized = jax.jit(jax.vmap(lambda key, ids: nn.unbox(model.init(key, ids))))

    def draw(seed):
        ids = np.random.default_rng([0x0D, seed]).integers(0, 17, (RECORDS_A_DRAW, *held["ids"].shape))
        ids = ids.astype(held["ids"].dtype)
        with jax.default_device(cpu):
            keys = jax.random.split(jax.random.key(seed), RECORDS_A_DRAW)
            return jax.device_get(initialized(keys, ids)), ids

    def each(run, weights, ids, stack):
        """`run` over each record of a draw, its results stacked by `stack`."""
        results = [run(jax.tree.map(lambda leaf, at=at: leaf[at], weights), ids[at])
                   for at in range(RECORDS_A_DRAW)]
        return jax.tree.map(lambda *leaves: stack(leaves), *results)

    @as_given
    def ours(weights, ids):
        with jax.default_device(cpu), jax.default_matmul_precision(FP32_SUMS):
            return each(lambda *record: jax.device_get(current(*record)), weights, ids, np.stack)

    @as_given
    def theirs(weights, ids):
        with jax.default_device(cpu):
            return each(lambda *record: jax.device_get(exported(*record)), weights, ids, np.stack)

    def truth(weights, ids):
        with jax.enable_x64(new_val=True), jax.default_device(cpu):
            return each(wide.call, weights, ids, jnp.stack)

    assert_as_exact(ours, theirs, draw, "an old record against its export", seeds=SEEDS["old record"],
                    truth_fn=truth)


def flax_with_keep(query, value, mask, rng, rate: float) -> jax.Array:
    """Flax's attention arithmetic under `dew`'s dropout draw: the weights of `query` against itself under
    `mask`, times the keep draw `dropout_keep` takes from `rng` (the draw `scaled_dot_product_attention`
    takes), then the value product. Flax's own dropout is a bernoulli draw of another stream, so the keep
    is materialized here and the arithmetic around it is flax's."""
    weights = nn.dot_product_attention_weights(query, query, mask=mask, deterministic=True)
    keep = dropout_keep(dropout_seed(rng), rate, weights.shape)
    scale = jnp.asarray(1 / (1 - rate), weights.dtype)
    return jnp.einsum("...hqk,...khd->...qhd", weights * jnp.where(keep, scale, 0), value)


def decoded_against_full(model, prompt: int, label: str, seeds: int, length=SEQ, **shape):
    """Check 1: `model`'s prefill of `prompt` tokens and single-token steps on par with its full passes
    from position `prompt - 1` over drawn variables and tokens, each step's at the width it reads
    (`as_stepped`), the truth the model's one full pass in float64. A model whose logits a scaling
    divides is run unscaled in float64 and divided there, since the model divides its states in fp32."""
    def decoded(params, ids):
        return decode_logits(model, params, ids[:, :prompt], ids[:, prompt:])

    forward = jax.jit(model.apply)

    def stepped(params, ids):
        # The widths a cached decode of the prefill computes, from its last prompt position on.
        return as_stepped(lambda tokens: forward(params, tokens), ids, prompt)[:, prompt - 1:]

    def full(model, divided=1.0):
        return jax.jit(lambda params, ids: model.apply(params, ids)[:, prompt - 1:] / divided)

    wide = float64(model.clone(logits_scaling=1.0))
    assert_as_exact(decoded, stepped, drawn(model, length=length, **shape), label, seeds=seeds,
                    truth_fn=full(wide, model.logits_scaling))


@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_a_cached_prompt_reads_its_cache_under_a_chosen_template(stack_scan):
    """A prompt prefilled into the cache under `chosen(attention='template')` builds no mask, so the mask's
    kernel is never decided and the template takes the call (row 2662: decided eagerly, the template's
    refusal of a mask raised), in a scanned stack too, whose residual dtype's abstract layer opens only
    the call's collections (row 4101: opened beyond them, its attention sowed QK-Clip maxima over a mask
    and the cache's making was refused): its logits on par with the xla kernel's uncached forward from
    the float64 forward over drawn weights and prompts (check 1)."""
    model = tiny()
    made, step = decode_steps(model)

    def prefilled(params, prompt):
        with chosen(attention='template'):
            return step(params, made(params, prompt.shape[0]), prompt)[0]

    assert_as_exact(prefilled, attending('xla')(applied(model)), drawn(model, length=6),
                    "cached prefill on a chosen template", seeds=SEEDS['cached prefill'],
                    truth_fn=applied(float64(model)))


def test_a_softcapped_call_is_the_capped_softmax_on_every_path_it_takes(rng):
    """Gemma 2's tanh on the logits, against the equation on a hand-computed
    case: reference and xla agree with it, and a bf16 'auto' call is that same
    math, check 1 on whatever kernel it runs (the accuracy gate decides, never
    one kernel's equality to another's, nor which kernel it is), while cudnn
    raises a ValueError naming the implementation.
    A cap of 2 on logits of order 10 changes the weights by a wide margin;
    an uncapped path moves the output. Each path is on par with the equation
    from its float64 run over drawn calls (check 1)."""
    def draw(seed):
        return tuple(jax.random.normal(k, (1, 6, 2, 8)) * 3
                     for k in jax.random.split(jax.random.fold_in(rng, seed), 3))

    def equation(query, key, value):
        scaled = jnp.einsum('bqhd,bkhd->bhqk', query, key) / np.sqrt(8)
        capped = 2.0 * jnp.tanh(scaled / 2.0)
        causal = np.tril(np.ones((6, 6), bool))
        weights = jax.nn.softmax(jnp.where(causal, capped, -jnp.inf), axis=-1)
        return jnp.einsum('bhqk,bkhd->bqhd', weights, value)

    def attention(implementation, **dtype):
        def run(query, key, value):
            halves = [x.astype(dtype.get("dtype", x.dtype)) for x in (query, key, value)]
            return scaled_dot_product_attention(*halves, causal=True, softcap=2.0,
                                                implementation=implementation).astype(query.dtype)
        return run

    query, key, value = draw(0)
    uncapped = scaled_dot_product_attention(query, key, value, causal=True)
    assert not np.array_equal(np.asarray(uncapped), np.asarray(equation(query, key, value)))
    for implementation in ("reference", "xla"):
        assert_as_exact(jax.jit(attention(implementation)), jax.jit(equation), draw,
                        f"{implementation} softcap", seeds=SEEDS['softcap'])

    def bf16_equation(query, key, value):
        # The equation on the bf16 operands in fp32, its output rounded to bf16, as a bf16 call returns.
        halves = [x.astype(jnp.bfloat16).astype(jnp.float32) for x in (query, key, value)]
        return equation(*halves).astype(jnp.bfloat16).astype(query.dtype)

    assert_as_exact(attention('auto', dtype=jnp.bfloat16), jax.jit(bf16_equation), draw,
                    "routed bf16 softcap", seeds=SEEDS['routed softcap'], truth_fn=equation)
    halves = (query.astype(jnp.bfloat16), key.astype(jnp.bfloat16), value.astype(jnp.bfloat16))
    with pytest.raises(ValueError):
        scaled_dot_product_attention(*halves, causal=True, softcap=2.0, implementation='cudnn')


def bidirectional_reach(rng, implementation, path, kind):
    """Which positions move when token 6 of a two-layer bidirectional
    sliding stack changes, through the kernel's window, the validity mask or
    packed documents (one document, so the reach is the same)."""
    model = tiny(layer_types=('sliding_attention',) * 2, causal=False, kinds={'sliding_attention': kind})
    ids = tokens(rng)
    params = nn.unbox(model.init(rng, ids))
    inputs = {"plain": {}, "valid": {"attention_mask": jnp.ones(ids.shape, bool)},
              "packed": {"segment_ids": jnp.ones(ids.shape, jnp.int32),
                         "positions": jnp.broadcast_to(jnp.arange(SEQ), ids.shape)}}[path]
    with chosen(attention=implementation):
        baseline = model.apply(params, ids, **inputs)
        changed = model.apply(params, ids.at[:, 6].set((ids[:, 6] + 5) % VOCAB), **inputs)
    moved = jnp.any(baseline != changed, axis=(0, 2))
    return [int(index) for index in jnp.where(moved)[0]]


def hybrid(**overrides):
    """Qwen3.5's stack at toy size: three gated-delta-net layers, one gated
    full-attention layer with a partial rotary."""
    return tiny(**{'num_layers': 4, 'num_kv_heads': 2, 'head_dim': 8, 'output_gate': True,
                   'partial_rotary_factor': 0.5,
                   'layer_types': ('linear_attention',) * 3 + ('full_attention',),
                   'kinds': {'linear_attention': {'mixer': {
                       'class': 'gated_delta_net', 'fields': {'linear_num_key_heads': 2,
                       'linear_num_value_heads': 4, 'linear_key_head_dim': 6,
                       'linear_value_head_dim': 8, 'linear_conv_kernel_dim': 4}}}},
                   **overrides})


def test_a_hybrid_stack_decodes_as_it_scores_in_parallel(rng):
    """The test that catches a wrong recurrent state: a prefill of four
    tokens and eight single-token steps, every layer's state riding the
    flax cache collection (the delta net's recurrent memory and conv tail,
    the attention's KV cache), every argmax equal to the same twelve tokens
    scored at once.
    Each call is one compiled program, the decode's prefill and step the ones
    its check reads (`decode_steps`), where run op by op they took a minute
    of the test (ledger 3774)."""
    model = hybrid()
    ids = tokens(rng)
    params = nn.unbox(model.init(rng, ids))
    full = jax.jit(model.apply)(params, ids)
    made, step = decode_steps(model)
    cache = made(params, ids.shape[0])

    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(cache))

    incremental = decode_logits(model, params, ids[:, :4], ids[:, 4:], (made, step))
    assert jnp.array_equal(full[:, 3:].argmax(-1), incremental.argmax(-1))

    _, mutated = step(params, cache, ids[:, :4])
    kept, _ = step(params, mutated, ids[:, 4:5])
    zeroed = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.zeros_like(leaf) if jax.tree_util.DictKey("conv_state") in path else leaf,
        mutated)
    reset, _ = step(params, zeroed, ids[:, 4:5])
    assert not jnp.array_equal(kept, reset)


# --- packed batches -------------------------------------------------------

def packed_pair(rng, first=6, second=6):
    """A two-document row, with the segment ids and positions grain emits."""
    ids = tokens(rng, length=first + second)
    segment_ids = jnp.asarray([[1] * first + [2] * second] * ids.shape[0])
    positions = jnp.asarray(
        [list(range(first)) + list(range(second))] * ids.shape[0])
    return ids, segment_ids, positions


def test_a_layer_forcing_a_kernel_that_does_not_take_its_call_raises_naming_what_it_fails(rng):
    """A run naming cudnn for its attention (`chosen(attention='cudnn')`) forces it, so a call cudnn
    does not take raises, naming the kernel (`dew.nn.kernels.selection.select`), as torch's `sdpa_kernel`
    does, rather than running another kernel: here an fp32 model, packed or not. 'auto' runs both."""
    model = tiny()
    ids, segment_ids, positions = packed_pair(rng)
    params = nn.unbox(model.init(rng, ids))

    with pytest.raises(KernelRefused) as plain, chosen(attention='cudnn'):
        model.apply(params, ids)
    with pytest.raises(KernelRefused) as packed, chosen(attention='cudnn'):
        model.apply(params, ids, positions=positions, segment_ids=segment_ids)
    assert plain.value.kernel == packed.value.kernel == "cudnn"
    model.apply(params, ids, positions=positions, segment_ids=segment_ids)


GATED_SHAPE = (16, 128)
GATED_SEEDS = 8
"""The gated product's declared draws (`reference_error.seeds_for` of Torch's product and gradients on
them)."""
GATED_ACTIVATIONS = {"swiglu": jax.nn.silu, "geglu": functools.partial(jax.nn.gelu, approximate=True),
                     "geglu_exact": functools.partial(jax.nn.gelu, approximate=False)}
"""Each gated activation's float64 truth."""


def _expert_gated(activation):
    """One expert of `ExpertMLP` whose projections hand `gate` and `up` (each summed with `offset`
    times an eighth of its bf16 ulp, a value the program takes) to its gated product and the product
    out unchanged: `(gate, up, cotangent)` to the MLP's output and its input's gradient."""
    from dew.nn.moe import ExpertMLP

    tokens, width = GATED_SHAPE
    eye, zero = np.eye(width, dtype=np.float32), np.zeros((width, width), np.float32)
    kernels = {"gate_proj": np.vstack([eye, eye, zero, zero]), "up_proj": np.vstack([zero, zero, eye, eye]),
               "down_proj": np.hstack([eye, zero, zero, zero])}
    variables = {"params": {name: {"kernel": jnp.asarray(np.stack([kernel] * 2))}
                            for name, kernel in kernels.items()}}
    model = ExpertMLP(2, width, 4 * width, activation=activation, dtype=jnp.bfloat16)
    weights, indices = jnp.ones((tokens, 1), jnp.float32), jnp.zeros((tokens, 1), jnp.int32)

    def eighth_ulp(values):
        mantissa, exponent = jnp.frexp(values.astype(jnp.float32))
        return jnp.where(values != 0, jnp.ldexp(jnp.sign(mantissa), exponent - 11), 0.0)

    def run(gate, up, cotangent, offset):
        x = jnp.hstack([gate.astype(jnp.float32), offset * eighth_ulp(gate), up.astype(jnp.float32),
                        offset * eighth_ulp(up)]).astype(jnp.bfloat16)
        slot_cotangent = jnp.hstack([cotangent] + [jnp.zeros_like(cotangent)] * 3)
        return with_gradients(lambda x: model.apply(variables, x, weights, indices))(x, slot_cotangent)

    return run


def _blocks(dx):
    """The input gradient's four blocks: the gate's twice and the up's twice."""
    return tuple(jnp.split(dx, 4, axis=1))


def _torch_gated_gradients(activation, gate, up, cotangent):
    """Torch's bf16 gated product `act(gate) * up` (transformers' gated MLP, as
    tools/gated_product_reference.py runs it) and its gradients, in the input gradient's four blocks."""
    import torch.nn.functional as F

    act = {"swiglu": F.silu, "geglu": functools.partial(F.gelu, approximate="tanh"),
           "geglu_exact": F.gelu}[activation]
    # The bf16 inputs held in float32, which holds them exactly, and cast to bf16 inside the product,
    # whose bf16 output takes the cotangent at bf16.
    product, d_gate, d_up = torch_with_gradients(lambda gate, up: act(gate.bfloat16()) * up.bfloat16())(
        *(np.asarray(value, np.float32) for value in (gate, up, cotangent)))
    product, d_gate, d_up = (jnp.asarray(value, jnp.bfloat16) for value in (product, d_gate, d_up))
    return product, d_gate, d_gate, d_up, d_up


def nope_model(**overrides) -> CausalTransformer:
    return CausalTransformer(vocab_size=32, emb_features=32, num_layers=1, num_heads=4,
                             num_kv_heads=2, max_seq_len=16, qk_norm=False,
                             mixer=AttentionMixer(nope=True), **overrides)


def _rotate_half_reference(x, freqs_cos, freqs_sin, scale=None):
    """`dew.nn.rope`'s rotate-half as it was before its halves rotated in place, and as the HF
    decoders write it, `x cos + rotate_half(x) sin`, at least fp32."""
    cos = jnp.concatenate([freqs_cos, freqs_cos], axis=-1)
    sin = jnp.concatenate([freqs_sin, freqs_sin], axis=-1)
    cos, sin = (part[:, :, None, :] if part.ndim == 3 else part[None, :, None, :] for part in (cos, sin))
    wide = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    wide, passed = wide[..., :cos.shape[-1]], wide[..., cos.shape[-1]:]
    x1, x2 = jnp.split(wide, 2, axis=-1)
    out = jnp.concatenate([wide * cos + jnp.concatenate([-x2, x1], axis=-1) * sin, passed], axis=-1)
    return (out if scale is None else out * scale).astype(x.dtype)


def a_bf16_decoder_trains_and_serves_through_its_gpu_kernels():
    """One bf16 decoder through the GPU's own attention kernels in one process, every property judged
    together by check 1 from the model in float64 over drawn weights and tokens (the GPU's ones beside the
    xla kernel's):

    - a packed batch on cuDNN (`chosen(attention='cudnn')`), its documents the kernel's mask (an
      additive bias, `_attention_kernel`), its logits and every parameter's gradient on par with the xla
      kernel's: a packed training step's forward and backward;
    - a prompt prefilled into the cache under 'auto' reads it as the documents its tokens end, no mask,
      whatever kernel the GPU takes, on par with the uncached forward;
    - its decode steps, whose keys are the cache's filled slots, a count per row, reach cuDNN as its
      padding lengths rather than as a materialized mask (that mask sent Qwen3-0.6B's decode to xla's
      two dense dots over the whole cache on an RTX 4080, 1.00 against cuDNN's 0.30 ms a layer at 128
      rows), on par with the full pass at the widths each reads;
    - a prefill of left-padded prompts, its rows' padding the selector's key validity
      (docs/performance.md, the prefill's attention), on par with the full pass over the real tokens."""
    model = tiny(dtype=jnp.bfloat16, num_kv_heads=2, head_dim=32)
    wide = float64(model)
    # Its batch's layout and cotangent made on the host as NumPy arrays (`ahead_on_the_host(wherever=True)`):
    # identical bits and no device sharding in the arms' statements across CPU prepare and GPU run (rows
    # 7858, 7859, 11967).
    with ahead_on_the_host(wherever=True):
        _, segment_ids, positions = jax.device_get(packed_pair(jax.random.key(0)))
        cotangent = jax.device_get(jax.random.normal(jax.random.key(1), (2, SEQ, VOCAB), jnp.float32))
        valid = jax.device_get(jnp.ones((2, SEQ), bool).at[0, :3].set(False))
    packed = {"positions": positions, "segment_ids": segment_ids}
    prompt = 4
    made, step = decode_steps(model)
    prefill = jax.jit(lambda params, cache, ids: model.apply(
        {**params, 'cache': cache}, ids, attention_mask=valid, decode=True, mutable=['cache'])[0])

    def trained(model):
        def loss(params, variables, ids):
            logits = model.apply({**variables, 'params': params}, ids, **packed)
            return jnp.sum(logits.astype(jnp.float32) * cotangent.astype(logits.dtype)), logits
        gradient = jax.grad(loss, has_aux=True)
        return jax.jit(lambda variables, ids: gradient(variables['params'], variables, ids))

    def held(logits):
        # A padded slot's logits are no contract: the real tokens' are held.
        return jnp.where(valid[..., None], logits, 0)

    def full(model):
        forward = jax.jit(model.apply)
        padded = jax.jit(lambda params, ids: held(model.apply(params, ids, attention_mask=valid)))
        training = trained(model)

        def run(params, ids):
            gradients, logits = training(params, ids)
            return {"packed logits": logits, "packed gradients": gradients,
                    "cached prefill": forward(params, ids),
                    "decode steps": forward(params, ids)[:, prompt - 1:],
                    "padded prefill": padded(params, ids)}
        return run

    @attending('xla')
    def stepped_reference(params, ids):
        reference = full(model)(params, ids)
        # The widths a cached decode computes, from its last prompt position on.
        stepped = as_stepped(lambda tokens: model.apply(params, tokens), ids, prompt)
        reference["decode steps"] = stepped[:, prompt - 1:]
        return reference

    training = attending('cudnn')(trained(model))

    def ours(params, ids):
        gradients, logits = training(params, ids)
        return {"packed logits": logits, "packed gradients": gradients,
                "cached prefill": step(params, made(params, ids.shape[0]), ids)[0],
                "decode steps": decode_with((made, step), params, ids[:, :prompt], ids[:, prompt:]),
                "padded prefill": held(prefill(params, made(params, ids.shape[0]), ids))}

    assert_as_exact(ours, stepped_reference, drawn(model), "a bf16 decoder on its GPU kernels",
                    seeds=SEEDS['gpu kernels'], truth_fn=full(wide))


@attending("reference")
def test_learned_positions_continue_from_the_models_own_count_whatever_its_first_layer(rng):
    """Learned positions read a cached call's places from the model's own count of each row's real
    tokens (`DecodeCursor`), whatever mixer its first layer runs: Qwen3.5's stack, whose first layers
    are gated delta nets that keep no cursor, decodes on par with its full pass (check 1), where every
    cached step read position 0 off a first layer with no cursor (audit NN-A5)."""
    model = hybrid(position_embedding='learned', partial_rotary_factor=None)
    decoded_against_full(model, 4, "learned hybrid decode", SEEDS['learned hybrid decode'], batch=16)
