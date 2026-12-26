"""Gated DeltaNet against the transformers 5.16.1 reference, at fp32.

Dew's forms of the rule (chunked and recurrent, from a zero memory or a given one, a sequence cut in two),
its causal conv and one whole layer are held by check 1 to transformers' own code run live
(`torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`, `F.conv1d`, `Qwen3_5GatedDeltaNet`,
modeling_qwen3_5.py) on drawn operands of the fixture's geometry, the truth each computation in float64.
tests/fixtures/linear_attention (tools/qwen_linear_reference.py) holds that geometry and the layer's weights.

The two bugs the port hit on the way, an inclusive instead of a strictly lower triangle in the in-chunk
operator (the reference's masked_fill zeroes the diagonal) and the memory read as `S q` instead of `q^T S` in
the recurrent form, moved the output by 1.5e-1 and 4.7e-1, far past the reference's own error (about 1e-7).
"""

import dataclasses
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from delta_rule_support import fused_step, recurrence, through
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from kernel_compile import gate_generations
from model_support import as_stepped, decode_through, float64_twin
from reference_error import as_given, assert_as_exact, widened, without_ynn

from dew.nn.inputs import MixerCall
from dew.nn.kernels import generation, recurrence as kernel
from dew.nn.kernels.recurrence import CHUNK_SIZE
from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule
from dew.nn.kernels.recurrence_mainloop import Tiles, xla_mainloop
from dew.nn.linear import KEY_STEP, STEP, GatedDeltaNet, recurrent_gated_delta_rule
from dew.nn.mixers.mamba2 import SSD
from dew.nn.precision import l2norm

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "linear_attention"

SHARDED_SEEDS = 8
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`), sized by
`seeds_for`: the fewest for which one device compared with itself resolves the factor, 8 at each of its seven
sites (DEW_CHECK1_QUALIFY, where 128 were declared). Run as one map task of its 8 (`check1_shards`, whose
counts the plan reads as literals); at 128 a case exceeded a task's budget and ran as map tasks of 16."""


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURES / "gated_delta_net.npz"))


@pytest.fixture(scope="module")
def geometry():
    return json.loads((FIXTURES / "config.json").read_text())


def decode_operands(rng, rows: int, heads: int, width: int, held=jnp.float32):
    """A decode token's operands from `rng`: unit queries and keys, values, a log decay in (-3, 0], a
    write gate in [0, 1), each fp32, and a memory of scale 0.1 held in `held`."""
    unit = [rng.normal(size=(rows, 1, heads, width)) for _ in range(2)]
    query, key = (jnp.asarray(x / np.linalg.norm(x, axis=-1, keepdims=True), jnp.float32) for x in unit)
    value = jnp.asarray(rng.normal(size=(rows, 1, heads, width)), jnp.float32)
    g = jnp.asarray(-rng.random((rows, 1, heads)) * 3, jnp.float32)
    beta = jnp.asarray(rng.random((rows, 1, heads)), jnp.float32)
    state = jnp.asarray(rng.normal(size=(rows, heads, width, width)) * 0.1, held)
    return query, key, value, g, beta, state


def portable(query, key, value, g, beta, state=None, starts=None, chunk: int = CHUNK_SIZE):
    """The gated rule on the portable math (`recurrence_mainloop.xla_mainloop`), the port of
    `torch_chunk_gated_delta_rule` a GPU does not run: it runs fla's kernels, held to fla's numbers
    (tests/test_fla_gdn.py). A decay a key dimension's `[..., K]`, a head's as given."""
    if g.ndim == 4 and g.shape[-1] == 1:
        g = g[..., 0]
    # At its operands' width: fp32 over 16-bit or fp32 operands, float64 over a truth's.
    work = jnp.promote_types(jnp.result_type(query, key, value), jnp.float32)
    return xla_mainloop(Tiles(chunk), query, key, value, g, beta, state, starts, scale=key.shape[-1] ** -0.5,
                        delta=True, dtype=work)


def torch_chunked(query, key, value, g, beta, state=None):
    """The transformers chunk rule, with the layer's query and key normalization."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    return torch_chunk_gated_delta_rule(
        *(torch.as_tensor(np.asarray(x)) for x in (query, key, value, g, beta)),
        initial_state=None if state is None else torch.as_tensor(np.asarray(state)),
        output_final_state=True, use_qk_l2norm_in_kernel=True)


def normalized(rule):
    def run(query, key, value, g, beta, state=None):
        with jax.default_matmul_precision("highest"):
            return rule(l2norm(query), l2norm(key), value, g, beta, state)
    return run


PACKED_RULE_SEEDS = {(1, False): 8, (1, True): 8, (8, False): 8, (8, True): 8}
"""Declared seeds for check 1, sized by `seeds_for` (DEW_CHECK1_QUALIFY: 8 at each, where an earlier
sizing gave more): the separate documents' chunked rule against
the float64 recurrence, for each decay width and strength."""


@pytest.mark.parametrize("strong", [False, True], ids=["drawn decay", "strong decay"])
@pytest.mark.parametrize("decay_width", [1, 8], ids=["per head", "per key dimension"])
def test_the_chunked_rule_runs_packed_documents_as_each_runs_alone(decay_width, strong):
    """`the_chunked_rule_runs_packed_documents_as_each_runs_alone` at each decay width and strength, its
    reference's documents traced once (`delta_rule_support.recurrence`), where four documents traced apart
    exceeded a case's budget (row 3772)."""
    the_chunked_rule_runs_packed_documents_as_each_runs_alone(decay_width, strong)


def the_chunked_rule_runs_packed_documents_as_each_runs_alone(decay_width, strong):
    """Packed documents in the chunked rule, one starting on a chunk's first token, one four tokens before a
    chunk's end and one spanning chunks: each document's output, the final memory and every gradient
    on par with the chunked rule on each document alone, both measured from the float64 recurrence.
    The first document reads the row's memory and every other starts from zero. Each draw has fresh
    operands and cotangents, with the key and value dimensions consistently permuted, an exact
    symmetry of the rule. Decay is per head (the gated delta net) or per key dimension (Kimi delta
    attention); at a strong decay (-4 a token) an earlier document sits 96 below the last one's,
    past exp's fp32 range."""
    batch, length, heads, width, chunk = 1, 160, 2, 8, 32
    begins = (0, 32, 60, 110)
    starts = np.zeros((batch, length), bool)
    starts[0, list(begins[1:])] = True

    def draw(seed):
        keys = jax.random.split(jax.random.key(23 + seed), 8)
        q = l2norm(jax.random.normal(keys[0], (batch, length, heads, width)))
        k = l2norm(jax.random.normal(keys[1], (batch, length, heads, width)))
        v = jax.random.normal(keys[2], (batch, length, heads, width))
        g = (jnp.full((batch, length, heads, decay_width), -4.0) if strong else
             -jnp.exp(jax.random.normal(keys[3], (batch, length, heads, decay_width)) - 2.0))
        beta = jax.nn.sigmoid(jax.random.normal(keys[4], (batch, length, heads)))
        h0 = 0.1 * jax.random.normal(keys[5], (batch, heads, width, width))
        do = jax.random.normal(keys[6], v.shape)
        dht = 0.1 * jax.random.normal(keys[7], h0.shape)
        rng = np.random.default_rng(seed)
        key_order, value_order = rng.permutation(width), rng.permutation(width)
        q, k = (x[..., key_order] for x in (q, k))
        v, do = (x[..., value_order] for x in (v, do))
        h0, dht = (x[..., key_order, :][..., value_order] for x in (h0, dht))
        if decay_width > 1:
            g = g[..., key_order]
        return q, k, v, g, beta, h0, do, dht

    def packed(*args):
        return portable(*args, starts=jnp.asarray(starts), chunk=chunk)

    def chunked(*args):
        return portable(*args, chunk=chunk)

    def evaluated(rule, *inputs):
        with jax.default_matmul_precision("highest"):
            return through(rule, *inputs[6:])(*inputs[:6])

    dew = jax.jit(functools.partial(evaluated, packed))
    reference = jax.jit(functools.partial(
        evaluated, functools.partial(recurrence, cuts=(begins,), rule=chunked)))
    truth = jax.jit(functools.partial(evaluated, functools.partial(recurrence, cuts=(begins,))))
    label = f"packed delta rule {decay_width=} {strong=}"
    assert_as_exact(dew, reference, draw, label, seeds=PACKED_RULE_SEEDS[decay_width, strong], truth_fn=truth)


def layer_params(reference):
    """The reference layer's state_dict under dew's names: Linear weights
    transposed to [in, out], everything else as it stands."""
    def leaf(name):
        return jnp.asarray(reference[f"layer.{name}"])
    return {"params": {
        "in_proj_qkv": {"kernel": leaf("in_proj_qkv.weight").T},
        "in_proj_z": {"kernel": leaf("in_proj_z.weight").T},
        "in_proj_b": {"kernel": leaf("in_proj_b.weight").T},
        "in_proj_a": {"kernel": leaf("in_proj_a.weight").T},
        "out_proj": {"kernel": leaf("out_proj.weight").T},
        "conv1d": {"weight": leaf("conv1d.weight")},
        "norm": {"weight": leaf("norm.weight")},
        "A_log": leaf("A_log"),
        "dt_bias": leaf("dt_bias"),
    }}


def layer(geometry) -> GatedDeltaNet:
    return GatedDeltaNet(
        emb_features=geometry["hidden_size"],
        num_k_heads=geometry["linear_num_key_heads"],
        num_v_heads=geometry["linear_num_value_heads"],
        head_k_dim=geometry["linear_key_head_dim"],
        head_v_dim=geometry["linear_value_head_dim"],
        conv_kernel=geometry["linear_conv_kernel_dim"],
        norm_eps=geometry["rms_norm_eps"])


DECODE_SEEDS = 8
"""The layer's cached decode's declared check-1 seeds against its parallel forward at each step's width,
an fp32 layer's and a bf16 one's alike, sized by `seeds_for` on armada."""
DECODED = 32
"""A decode check's drawn positions: a prefill of 5 and 27 steps past it, which the conv tail and the
recurrent memory cross, the parallel forwards from 25 positions on past a chunk (24 tokens at these
keys' width, `held_chunk`). Each step's parallel forward is a program of its own width in the check's,
whose compile sets the test's time: over the recording's 70 positions it exceeded a task's budget, as
did map tasks of 4 seeds."""


def decoded_draw(recorded: np.ndarray, positions: int = DECODED):
    """A check's draw of hidden states: inputs `positions` long (a decode check's `DECODED`), of `recorded`'s
    rows, width and scale."""
    def draw(seed):
        rng = np.random.default_rng([0x2739, seed])
        shape = (*recorded.shape[:1], positions, *recorded.shape[2:])
        return (jnp.asarray(rng.standard_normal(shape) * recorded.std(), jnp.float32),)
    return draw


@pytest.mark.parametrize("householders", [1, 2])
def test_the_layer_decodes_as_it_prefills(reference, geometry, householders):
    """A prefill against the cache and single-token steps after it, on the reference's own weights over
    drawn inputs of the recording's width and scale (`DECODED` positions), on par with the parallel
    forward at each step's width (`as_stepped`) from the float64 layer's forward (check 1, ledger
    2739): the conv tail and the recurrent memory both have to cross the step boundary; as fla's gated
    DeltaProduct too (`householders`, drawn weights, 12 positions), each token's updates on both paths."""
    module = layer(geometry).clone(householders=householders)
    recorded = reference["layer.hidden"]
    variables = (layer_params(reference) if householders == 1
                 else nn.unbox(module.init(jax.random.key(9714), jnp.asarray(recorded[:, :1]))))

    draw = decoded_draw(recorded, DECODED if householders == 1 else 12)

    wide = float64_twin(module)
    assert_as_exact(lambda hidden: decode_through(module, variables, hidden, prefill=5)[0],
                    lambda hidden: as_stepped(lambda held: module.apply(variables, held), hidden, 5),
                    draw, "gated delta net decode", seeds=DECODE_SEEDS,
                    truth_fn=lambda hidden: wide.apply(widened(variables), hidden))


def test_a_bf16_layer_decodes_its_state_in_bf16_on_par_with_its_prefill(reference, geometry):
    """A bf16 layer at the default matmul precision holds its decode state in
    bf16, as vLLM does, and runs the rule in fp32: over drawn inputs, a prefill
    and single-token steps after it on par with the bf16 parallel forward at
    each step's width (`as_stepped`, its chunk state in fp32) from the float64
    layer's forward (check 1, ledger 2739); the conv state, the projections'
    own bf16 values, is held as they are. Asked for the highest precision, as
    this lane runs, it holds fp32."""
    module = layer(geometry)
    variables = layer_params(reference)
    recorded = reference["layer.hidden"]
    narrow = module.clone(dtype=jnp.bfloat16)
    exact = narrow.apply(variables, jnp.asarray(recorded)[:, :1], MixerCall(decode=True),
                         mutable=["cache"])[1]["cache"]
    assert {leaf.dtype for leaf in jax.tree.leaves(exact)} == {jnp.dtype(jnp.float32)}
    with jax.default_matmul_precision("default"):
        _, cache, _ = decode_through(narrow, variables, jnp.asarray(recorded), prefill=5)
    assert {leaf.dtype for leaf in jax.tree.leaves(cache)} == {jnp.dtype(jnp.bfloat16)}

    draw = decoded_draw(recorded)

    def at_default(run):
        """`run` compiled as the gate compiles two Dew arms (`without_ynn`) at the default matmul
        precision, as a bf16 layer's users run it, and run as given."""
        compiled = without_ynn(run)

        @as_given
        def ran(hidden):
            with jax.default_matmul_precision("default"):
                return compiled(hidden)
        return ran

    wide = float64_twin(module)
    assert_as_exact(at_default(lambda hidden: decode_through(narrow, variables, hidden, prefill=5)[0]),
                    at_default(lambda hidden: as_stepped(lambda held: narrow.apply(variables, held), hidden,
                                                         5)),
                    draw, "bf16 gated delta net decode", seeds=DECODE_SEEDS,
                    truth_fn=lambda hidden: wide.apply(widened(variables), hidden))


ALIGNED_SEEDS = {"chunked": 8, "portable": 8}
"""The aligned keys' declared draws of each chunked form against `torch_chunk_gated_delta_rule` (check 1),
sized by `seeds_for` on armada."""


def aligned_draw(seed: int):
    """Keys nearly aligned within a chunk (a shared direction plus 0.05 of noise, normalised), unit queries,
    normal values, a slow decay (`-0.01 U(0, 1)`) and a write gate near one (`0.99 + 0.01 U(0, 1)`), fp32: the
    case real checkpoints reach."""
    rng = np.random.default_rng([0xA119, seed])
    batch, length, heads, width = 1, 128, 2, 16
    key = rng.normal(size=(1, 1, heads, width)) + 0.05 * rng.normal(size=(batch, length, heads, width))
    query = rng.normal(size=(batch, length, heads, width))
    value = rng.normal(size=(batch, length, heads, width))
    g = -0.01 * rng.random((batch, length, heads))
    beta = 0.99 + 0.01 * rng.random((batch, length, heads))
    query, key = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (query, key))
    return tuple(jnp.asarray(x, jnp.float32) for x in (query, key, value, g, beta))


@pytest.mark.parametrize("form", ALIGNED_SEEDS)
def test_the_chunked_rule_holds_with_aligned_keys(form):
    """Keys nearly aligned within a chunk, the write gate near one and a slow decay: each chunked form's
    output and memory (the public rule, at its own chunk, and the portable math at the upstream's 64) on
    par with `torch_chunk_gated_delta_rule`'s, the chunked form they port, from that form in float64 (check
    1). Held to the token-by-token recurrence instead, the portable form measured 2.4 times the recurrent
    form's error at these draws (40 seeds), and it is on par with the upstream chunked form's there."""
    from interop_support import torch_arms

    reference_arm, truth = torch_arms(torch_chunked, torch_chunked)
    dew = normalized({"chunked": chunk_gated_delta_rule, "portable": portable}[form])
    assert_as_exact(dew, reference_arm, aligned_draw, f"the {form} rule at aligned keys",
                    seeds=ALIGNED_SEEDS[form], truth_fn=truth)


DECODE_FORMS = {"a decay a head": STEP, "a decay a key dimension": KEY_STEP, "a rated decay": SSD}
"""The decode step's forms as their layers declare them: the gated delta net's decay a head (`linear.STEP`,
through serving's `linear.decode_gated_delta_rule`), Kimi delta attention's decay a key dimension
(`linear.KEY_STEP`) and Mamba-2's rated scan with its skip (`mamba2.SSD`), each through
`linear.stepped_per_shard`."""


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis, split", [("data", 0), ("tensor", 2)])
@pytest.mark.parametrize("form", list(DECODE_FORMS))
def test_the_decode_step_keeps_the_kernel_contract_on_a_mesh(form, axis, split):
    """One decode token of each form (`DECODE_FORMS`) through its layer's per-shard call over rows split two
    ways or heads split two ways, idle rows among the drawing ones: the gated delta net's through serving's
    wrapper (`decode_gated_delta_rule`: its tokens `[B, 1, H, D]` sliced, cast and its queries scaled),
    held to the recurrence in float64; Kimi delta attention's and Mamba-2's (a rated decay's queries and keys
    a group's of two value heads, its rate and skip a head's) through `stepped_per_shard`, held to the
    portable step's in float64 (`recurrence.step_reference`). Each output and state within the float64 gate
    of one device's (an idle row's output zeros and its state as it was), no operand or state moved between
    devices (`sharded.assert_runs_per_shard`). Off a GPU the kernel interprets."""
    from jax.sharding import Mesh, PartitionSpec
    from sharded import assert_runs_per_shard

    from dew.nn.linear import decode_gated_delta_rule, stepped_per_shard

    # A model's 128 keys and values a head, as the template's step takes them (a thread a value column).
    rows, heads, groups, width = 4, 4, 2, 128
    hooks = DECODE_FORMS[form]
    rated = hooks.rated
    active = jnp.asarray([True, False, True, False])
    at = {0: 0, 2: 1}[split]

    def spec(rank: int, dim: int | None):
        return PartitionSpec(*(axis if each == dim else None for each in range(rank)))

    if hooks is STEP:
        def draw(seed):
            return (*decode_operands(np.random.default_rng(2 + seed), rows, heads, width), active)

        stepped = decode_gated_delta_rule

        @as_given
        def exact(*operands):
            """The recurrence in float64, an idle row's output zero and its state as it was."""
            out, final = recurrent_gated_delta_rule(*operands[:6])
            drawing = np.asarray(operands[6])[:, None, None, None]
            return np.where(drawing, np.asarray(out), 0.0), np.where(drawing, np.asarray(final), operands[5])

        # Its tokens `[B, 1, H, ...]` split at their rows or heads (`split`), its state at `at`.
        specs = [spec(4, split)] * 3 + [spec(3, split)] * 2 + [spec(4, at), spec(1, split)]
    else:
        def draw(seed):
            rng = np.random.default_rng(3 + seed)
            unit = [rng.normal(size=(rows, groups if rated else heads, width)) for _ in range(2)]
            query, key = (jnp.asarray(x / np.linalg.norm(x, axis=-1, keepdims=True), jnp.float32)
                          for x in unit)
            value = jnp.asarray(rng.normal(size=(rows, heads, width)), jnp.float32)
            beta = jnp.asarray(rng.random((rows, heads)), jnp.float32)
            state = jnp.asarray(rng.normal(size=(rows, heads, width, width)) * 0.1, jnp.float32)
            if rated:
                rate = jnp.asarray(-rng.random(heads) * 3, jnp.float32)
                skip = jnp.asarray(rng.normal(size=heads), jnp.float32)
                return query, key, value, rate, beta, state, active, skip
            decay = jnp.asarray(-rng.random((rows, heads, width)) * 3, jnp.float32)
            return query, key, value, decay, beta, state, active

        def given(decay_or_rate, skip):
            return {"rate": decay_or_rate, "skip": skip} if rated else {"log_decay": decay_or_rate}

        def stepped(query, key, value, decay_or_rate, beta, state, active, skip=None):
            passed = given(decay_or_rate, skip)
            return stepped_per_shard(hooks, state, query, key, value, passed.pop("log_decay", None), beta,
                                     active, **passed)

        @as_given
        def exact(query, key, value, decay_or_rate, beta, state, active, skip=None):
            with jax.enable_x64(new_val=True):
                out, _, final = kernel.step_reference(hooks, kernel.Step(
                    jnp.asarray(state, jnp.float64), query=query, key=key, value=value, beta=beta,
                    active=active, **given(decay_or_rate, skip)), dtype=jnp.float64)
                return np.asarray(out), np.asarray(final)

        # A row-shaped operand split on its rows or its heads; a head's rate and skip on the heads alone.
        per_head = spec(1, 0 if split == 2 else None)
        specs = [spec(3, at)] * 3 + [per_head if rated else spec(3, at), spec(2, at), spec(4, at),
                                     spec(1, 0 if split == 0 else None), *([per_head] if rated else [])]
    mesh = Mesh(np.asarray(jax.devices()[:2]), (axis,))
    # The kernel aliases its state into its output, and serving donates it (`donate`).
    assert_runs_per_shard(stepped, draw, specs, mesh, f"{form} decode split over {axis}",
                          seeds=SHARDED_SEEDS, truth_fn=exact, donate=(5,))


def fused_layer(heads, width, dtype) -> GatedDeltaNet:
    """A gated delta net of `heads` value heads over half as many key heads, `width` wide, in `dtype`."""
    return GatedDeltaNet(emb_features=64, num_k_heads=heads // 2, num_v_heads=heads, head_k_dim=width,
                         head_v_dim=width, dtype=dtype)


@functools.cache
def fused_prefill(heads, width, dtype):
    """`fused_layer`, and its weights from a key and its cache after a prefill of hidden states by one
    program, which every seed of a check's draws runs."""
    layer, step = fused_layer(heads, width, dtype), MixerCall(decode=True)

    @jax.jit
    def prefilled(key, hidden):
        variables = nn.unbox(layer.init(key, hidden[:, :1]))
        variables = {**variables, "params": {**variables["params"], "A_log": jnp.linspace(-1.0, 1.0, heads),
                                             "dt_bias": jnp.linspace(0.5, 1.5, heads)}}
        allocated = layer.apply(variables, hidden[:, :1], step, mutable=["cache"])[1]
        return variables, layer.apply({**variables, **allocated}, hidden, step, mutable=["cache"])[1]["cache"]

    return layer, prefilled


def fused_case(heads, width, rows, dtype, held, seed: int = 0):
    """`fused_layer` and its cache after a 5-token prefill of `rows` rows in `dtype` with its recurrent
    state `held`, and the next token: the layer's own conv, gates, update and gated norm unfused, and the
    decode token's inputs as the fused step takes them (`fused_step`); the hidden states and the weights
    `seed`'s."""
    layer, prefilled = fused_prefill(heads, width, dtype)
    hidden = jax.random.normal(jax.random.key(7 + 2 * seed), (rows, 6, 64), jnp.float32).astype(dtype)
    variables, cache = prefilled(jax.random.key(8 + 2 * seed), hidden[:, :5])
    cache = {**cache, "recurrent_state": cache["recurrent_state"].astype(held)}
    return layer, variables, cache, hidden[:, 5:6]


def fused_inputs(layer, variables, cache, token):
    """The fused step's operands for `token` over `cache`, from the layer's own projections, as the
    layer hands them over on one device (`_fused_token`)."""
    mixed, z, b, a = layer.apply(variables, token, method=GatedDeltaNet._project)
    params = variables["params"]
    return (mixed[:, 0], cache["conv_state"], params["conv1d"]["weight"][:, 0, :], a[:, 0], b[:, 0],
            params["A_log"], params["dt_bias"], z[:, 0].reshape(z.shape[0], layer.num_v_heads, -1),
            params["norm"]["weight"], cache["recurrent_state"])


FUSED_SEEDS = 8
"""The fused decode step's declared draws against the unfused token (check 1): sized by `seeds_for` paired
with the fused step."""


@pytest.mark.parametrize("computed, held", [(jnp.float32, jnp.float32), (jnp.float32, jnp.bfloat16),
                                            (jnp.bfloat16, jnp.bfloat16)])
def test_the_fused_decode_step_computes_the_layers_token(computed, held):
    """A gated delta net's decode token in one launch (`fused_step`: the conv over the held history, the
    gates, the update and the gated norm), interpreted on a CPU at a small layer computing in `computed`:
    its output through the layer's projection and its state, fp32 or bf16, on par (check 1) with the layer's
    own unfused token, holding the same state, from the float64 layer's: its output against the unfused
    token's from the state read in fp32, its state against the unfused token's written back `held`; its
    history bit for bit the unfused token's, and its state's dtype the one it holds. A bf16 layer's fused
    token reads its output back in bf16, its projections' dtype, before the norm, as its unfused token
    does (row 6963). A GPU's widths are its flow's (tests/test_gpu_recurrence.py)."""
    heads, width, rows = 4, 128, 3
    layer = fused_layer(heads, width, computed)
    wide = layer.clone(dtype=jnp.float64)
    step = MixerCall(decode=True)

    def draw(seed):
        return fused_case(heads, width, rows, computed, held, seed)[1:]

    def unfused(module, variables, cache, token):
        read = {**cache, "recurrent_state": cache["recurrent_state"].astype(
            jnp.promote_types(cache["recurrent_state"].dtype, jnp.float32))}
        want = module.apply({**variables, "cache": read}, token, step, mutable=["cache"])[0]
        written = module.apply({**variables, "cache": cache}, token, step, mutable=["cache"])[1]["cache"]
        return want, written["recurrent_state"]

    def fused(variables, cache, token):
        out, history, state = fused_step(layer._fused_hooks(layer.dtype),
                                         *fused_inputs(layer, variables, cache, token), dtype=jnp.float32)
        flat = out.reshape(out.shape[0], 1, -1)
        return layer.apply(variables, flat, method=lambda module, out: module.out_proj(out)), history, state

    assert_as_exact(lambda *drawn: fused(*drawn)[::2], functools.partial(unfused, layer), draw,
                    f"the fused decode step, {heads} heads {width} wide computed in "
                    f"{jnp.dtype(computed).name}, held in {jnp.dtype(held).name}",
                    seeds=FUSED_SEEDS, truth_fn=functools.partial(unfused, wide))
    variables, cache, token = draw(0)
    _, history, state = jax.jit(fused)(variables, cache, token)
    after = layer.apply({**variables, "cache": cache}, token, step, mutable=["cache"])[1]["cache"]
    np.testing.assert_array_equal(np.asarray(history), np.asarray(after["conv_state"]))
    assert state.dtype == held


def test_gated_decode_fuses_only_while_the_local_heads_fit_one_wave():
    """A decode token over a bf16 state on a B300 fuses its conv, gates and norm in one launch while its
    heads fit a wave, else steps alone between them: on Rime's staged step of the one token where Rime runs
    (`recurrence.rime_token_declined`), else the template's."""
    from dew._rime import composites as rime_composites
    from dew.nn.linear import decode_kernel

    alone = "rime" if rime_composites.rime_composites_supported() else "step"
    with generation.assumed("sm103"):
        state = jax.ShapeDtypeStruct((1, 16, 128, 128), jnp.bfloat16)
        assert decode_kernel(state, groups=8, fuses=True) == "fused"
        assert decode_kernel(state, groups=8, fuses=False) == alone
        assert decode_kernel(state.update(shape=(32, 16, 128, 128)), groups=8, fuses=True) == alone
        with generation.chosen(delta_decode="step"):
            assert decode_kernel(state, groups=8, fuses=True) == "step"


def _widths_draw(rows: int, heads: int, key_width: int, value_width: int):
    """`decode_operands` at `key_width` keys and `value_width` values a head, by seed."""
    def draw(seed):
        rng = np.random.default_rng(5 + seed)
        query, key, value, g, beta, state = decode_operands(rng, rows, heads, max(key_width, value_width))
        return (query[..., :key_width] / jnp.linalg.norm(query[..., :key_width], axis=-1, keepdims=True),
                key[..., :key_width] / jnp.linalg.norm(key[..., :key_width], axis=-1, keepdims=True),
                value[..., :value_width], g, beta, state[..., :key_width, :value_width])
    return draw


def _stepped(kernel: str):
    """A decode token `[B, 1, H, D]` through `linear.decode_step`, which asks the decode selector for its
    kernel (`decode_kernel`, a caller with nothing to fuse), `kernel` named (`generation.chosen`)."""
    from dew.nn.linear import STEP, decode_step

    def decoded(query, key, value, g, beta, state):
        query, key, value = (x[:, 0] for x in (query, key, value))
        with generation.chosen(delta_decode=kernel):
            out, final = decode_step(STEP, state, query * key.shape[-1] ** -0.5, key, value, g[:, 0],
                                     beta[:, 0], None)
        return out[:, None], final
    return decoded


@as_given
def _widths_exact(query, key, value, g, beta, state):
    """The recurrence one token on in float64 (`recurrent_gated_delta_rule`)."""
    out, final = recurrent_gated_delta_rule(query, key, value, g, beta, state)
    return np.asarray(out), np.asarray(final)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("value_width", [512, 64])
def test_a_gated_delta_nets_decode_token_runs_the_step_at_fla_value_widths(value_width):
    """A gated delta net's decode token, its conv, gates and gated norm the fused step's to take, on an
    H100's route with the step named (`generation.chosen`, interpreted), at fla's default value heads of 512
    and of 64 over keys of 128 (two value heads over one key head): on par with the portable token (check 1,
    the layer in float64 the truth), the step's own widths holding where the fused step's (a value head a
    warpgroup, its norm reading a head whole) do not (`delta_decode_matrix.on_par`)."""
    import delta_decode_matrix

    layer = delta_decode_matrix.initialized("gated delta net", num_k_heads=1, num_v_heads=2,
                                            head_v_dim=value_width)
    with generation.assumed("sm90", interpreted=True):
        delta_decode_matrix.on_par(("sm90", "gated delta net", "step", "bfloat16"), layer)


def staged_form(form: str, rng, rows: int, tokens: int) -> tuple:
    """`(hooks, operands, C, (Hv, Dk, Dv))` of the named layer's decode token whole in the recurrence's step,
    its operands those of `tokens` tokens of `rows` rows but the conv's and the state, bf16 where a layer
    computes them and fp32 where they are its parameters."""
    from dew.nn import kda, norms
    from dew.nn.mixers import mamba2

    def drawn(*shape, dtype=jnp.bfloat16):
        return jnp.asarray(rng.standard_normal(shape), dtype)

    own = (rows, tokens)
    if form == "mamba2":
        # Two 64-wide heads a program, the step its own write gate, no delta rule, a skip and a conv's bias.
        heads, keys, width = 4, 128, 64
        channels = 2 * keys + heads * width
        hooks = dataclasses.replace(mamba2.FUSED, gates=kernel.Gates(write='step', limit=(0.0, float('inf'))))
        return hooks, {'gate': drawn(*own, heads), 'log_a': drawn(heads, dtype=jnp.float32),
                       'bias': drawn(heads, dtype=jnp.float32), 'skip': drawn(heads, dtype=jnp.float32),
                       'conv_bias': drawn(channels)}, channels, (heads, keys, width)
    heads, width = 4, 128
    gated = {'beta': drawn(*own, heads), 'z': drawn(*own, heads, width),
             'weight': drawn(width, dtype=jnp.float32)}
    if form == "kimi delta attention":
        hooks = dataclasses.replace(kda.FUSED, output=norms.OutputNorm(1e-5, 'sigmoid', read_in='bfloat16'))
        gated |= {'log_decay': -jnp.abs(drawn(*own, heads, width, dtype=jnp.float32)),
                  'beta': jax.nn.sigmoid(gated['beta'])}
        return hooks, gated, 3 * heads * width, (heads, width, width)
    gated |= {'gate': drawn(*own, heads), 'log_a': drawn(heads, dtype=jnp.float32),
              'bias': drawn(heads, dtype=jnp.float32)}
    # Half as many key heads as value heads.
    return (fused_layer(heads, width, jnp.bfloat16)._fused_hooks(jnp.bfloat16), gated, 2 * heads * width,
            (heads, width, width))


@pytest.mark.parametrize("held", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("form", ["gated delta net", "kimi delta attention", "mamba2"])
def test_a_staged_calls_tokens_are_its_decode_steps(form, held):
    """A staged call's tokens (a speculative block's one verify, `kv_cache.staged`) in one launch
    (`recurrence.steps`), interpreted on a CPU at each layer's fused hooks: every token's output, history and
    state, bf16 or fp32, bit for bit the decode step's (`recurrence.step`) from the history and state the one
    before it left, a padding token between two real ones leaving both as they were and its output zeros."""
    rows, tokens = 2, 3
    rng = np.random.default_rng(19341)
    hooks, operands, channels, (heads, keys, width) = staged_form(form, rng, rows, tokens)
    active = jnp.asarray([[True, True, True], [True, False, True]])
    given = kernel.Step(jnp.asarray(rng.standard_normal((rows, heads, keys, width)) * 0.1, held),
                        token=jnp.asarray(rng.standard_normal((rows, tokens, channels)), jnp.bfloat16),
                        held=jnp.asarray(rng.standard_normal((rows, 3, channels)), held),
                        taps=jnp.asarray(rng.standard_normal((channels, 4)), jnp.bfloat16),
                        active=active, **operands)
    own = [name for name in ('token', 'active', 'gate', 'log_decay', 'beta', 'z')
           if getattr(given, name) is not None]
    found = jax.jit(functools.partial(kernel.steps, hooks, dtype=jnp.float32))(given)

    step = jax.jit(functools.partial(kernel.step, hooks, dtype=jnp.float32))
    walked, entering = [], given
    for token in range(tokens):
        out, history, state = step(dataclasses.replace(
            entering, **{name: getattr(given, name)[:, token] for name in own}))
        walked.append((out, history, state))
        entering = dataclasses.replace(entering, held=history, state=state)
    outputs, histories, states = zip(*walked, strict=True)
    expected = (jnp.stack(outputs, axis=1), jnp.stack(histories), jnp.stack(states))
    for name, mine, theirs in zip(("output", "history", "state"), found, expected, strict=True):
        assert mine.dtype == theirs.dtype, name
        np.testing.assert_array_equal(np.asarray(mine.astype(jnp.float32)),
                                      np.asarray(theirs.astype(jnp.float32)), err_msg=name)
    np.testing.assert_array_equal(np.asarray(found[2][1, 1]), np.asarray(found[2][0, 1]))
    assert not np.any(np.asarray(found[0][1, 1]))


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("value_heads", [4, 2])
def test_a_decode_token_over_a_tensor_mesh_runs_the_step_where_each_shards_heads_fit_it(value_heads):
    """A decode token of 64-wide value heads over keys of 128 on an H100's route (interpreted), its heads
    split over a two-way tensor mesh (`stepped_per_shard`), the step named: the step's programs take two
    such heads each (`step.fits` on each shard's state), so a shard of two runs it per shard on par with the
    recurrence (`sharded.assert_runs_per_shard`), and a shard of one, no launch of the step's, refuses it."""
    from jax.sharding import Mesh, PartitionSpec
    from sharded import assert_runs_per_shard

    from dew.nn.kernels.selection import KernelRefused

    stepped = _stepped("step")
    heads = PartitionSpec(None, None, "tensor", None)
    specs = [heads] * 3 + [PartitionSpec(None, None, "tensor")] * 2 + [
        PartitionSpec(None, "tensor", None, None)]
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",))
    draw = _widths_draw(2, value_heads, 128, 64)
    with generation.assumed("sm90", interpreted=True):
        if value_heads == 2:
            placed = jax.device_put(draw(0), tuple(jax.NamedSharding(mesh, spec) for spec in specs))
            with pytest.raises(KernelRefused), jax.set_mesh(mesh):
                jax.jit(stepped)(*placed)
            return
        assert_runs_per_shard(stepped, draw, specs, mesh, "64-wide heads split over tensor",
                              seeds=SHARDED_SEEDS, truth_fn=_widths_exact, donate=(5,))


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", gate_generations(scoped=True))
def test_the_fused_step_compiles_within_each_gpus_resources(target):
    """The fused decode step, the recurrence template's step on Mosaic GPU, at Qwen3.5-0.8B's widths (16
    value heads over 16 key heads of 128, a conv of 4 taps over an fp32 history, a bf16 state) and at
    Qwen3.5-9B's value heads over half as many key heads, a token and a staged call's three keeping the last
    state alone (`recurrence.steps`, a verify's, which it serves) named onto it (`kernel` 'step': Rime's
    staged step takes them where Rime runs, `recurrence._rime_staged`, a launch Rime's emitter certifies),
    lowered for each GPU on this CPU and compiled by its compiler spill-free within its block
    (`kernel_compile.mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    def case(key_heads, value_heads, staged):
        rows, width = 8, 128
        channels = (2 * key_heads + value_heads) * width
        # A token's own operands lead with the rows, then a staged call's tokens.
        own = (rows, *staged)
        specs = (jax.ShapeDtypeStruct((*own, channels), jnp.bfloat16),
                 jax.ShapeDtypeStruct((rows, 3, channels), jnp.float32),
                 jax.ShapeDtypeStruct((channels, 4), jnp.bfloat16),
                 *(jax.ShapeDtypeStruct((*own, value_heads), jnp.bfloat16),) * 2,
                 *(jax.ShapeDtypeStruct((value_heads,), jnp.float32),) * 2,
                 jax.ShapeDtypeStruct((*own, value_heads, width), jnp.bfloat16),
                 jax.ShapeDtypeStruct((width,), jnp.float32),
                 jax.ShapeDtypeStruct((rows, value_heads, width, width), jnp.bfloat16))

        # The 9B's layer computing in bf16, its fused token's form (`_fused_hooks`).
        layer = GatedDeltaNet(emb_features=channels, num_k_heads=key_heads, num_v_heads=value_heads,
                              head_k_dim=width, head_v_dim=width, dtype=jnp.bfloat16)
        hooks = layer._fused_hooks(jnp.bfloat16)

        def run(*operands):
            return fused_step(hooks, *operands, dtype=jnp.bfloat16, several=bool(staged), kernel="step",
                              **({"last": True} if staged else {}))
        return run, specs

    cases = [KernelCase(f"fused/{key}x{value}{staged}",
                        lambda key=key, value=value, staged=staged: case(key, value, staged))
             for key, value in ((16, 16), (16, 32)) for staged in ((), (3,))]
    found = compile_mosaic_kernels(cases, target)
    assert found and not mosaic_failures(found), "\n".join(mosaic_failures(found))


