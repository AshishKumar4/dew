"""Multi-head latent attention on par with transformers 5.16.1, run live.

The blocks are tools/mla_reference.py's: tiny DeepseekV3Attention blocks with
and without the query LoRA (YaRN rope at the released spelling, interleaved
pairs) and a tiny DeepseekV32Attention with its DSA indexer and biased
projections, their weights the fixtures' (tests/fixtures/mla). Dew's block, its
input gradient and its decode are on par with the reference's float32 from the
reference run in float64 over drawn hidden states (check 1,
tests/reference_error.py); where two of Dew's paths compute one block (the
fused kernels against the reference one) they are on par with the reference
path from its float64 run, every parameter's gradient among them.

The V3.2 indexer's scores are relu'd sums, which tie at exactly zero at the
top-k boundary on most draws; `torch.topk` promises no order among equal
scores, so the reference arm and its float64 truth select by the order JAX
documents for `jax.lax.top_k`, the lower index first (`stable_top_k`), one of
the behaviours the reference permits, which changes no selection a score
decides. A draw keeps only inputs whose decided selections the reference's
own scores separate by more than MARGIN (`boundary_gap`), so float32 and
float64 select alike. The last section trains the V3.2 stack, mixer and
routed experts together, on the simulated mesh.
"""

import contextlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
from flax import linen as nn
from interop_support import fixture_arrays
from jax.sharding import PartitionSpec as P
from model_support import attending, decode_through, initialized, kept_by_slot
from quantized_basis import dequantized_in_own_basis
from recording import RecordingTracker
from reference_error import assert_as_exact, dew_path, widened
from selection_margins import indexer_margins
from tool_support import load

from dew.data.dataset import Loader
from dew.interop.decoder_parts import yarn_record
from dew.interop.hf_decoders import translate_weights
from dew.nn.attention import chosen_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inputs import MixerCall
from dew.nn.kv_cache import KVCache
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.rope import LongRopeScaling, RopeScaling, YarnScaling
from dew.nn.sharding import down_projection
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mla"
CONFIG = json.loads((FIXTURES / "config.json").read_text())
GENERATOR = load("mla_reference")
"""tools/mla_reference.py, whose configs and transformers classes build the reference blocks."""

SEEDS = {"v3 block": 16, "v3n block": 32, "v32 block": 8, "auto": 64, "decode": 8, "value columns": 8,
         "yarn": 16, "visibility": 16, "mla_v3 int8 latent decode": 8, "mla_v32 int8 latent decode": 8,
         "mla_v3 float8_e4m3fn latent decode": 8, "mla_v32 float8_e4m3fn latent decode": 8,
         "paged decode": 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` on armada: the most any of
a site's cases took."""

LENGTH = 28
"""The tokens of a drawn row: four times the fixtures' seven, so a draw's input gradient sums over
enough positions for the reference compared with itself to resolve (at seven, the block without the
query LoRA did not within 512 seeds)."""

MARGIN = 1e-3
"""The least selection margin a V3.2 draw admits (`boundary_gap`): four orders above the scores' fp32
rounding, so float64 and fp32 select the same keys."""


def fixture(name: str) -> dict:
    return fixture_arrays(FIXTURES / f"{name}.npz")


def yarn_of(settings: dict) -> YarnScaling:
    """The fixture's rope spelling as the mixer's yarn record."""
    return YarnScaling(**yarn_record(settings["rope_scaling"], "rope_scaling",
                                     int(settings["max_position_embeddings"])))


def mla_module(settings: dict, max_seq_len: int = 64,
               kv_cache: KVCache | None = None
               ) -> MultiHeadLatentAttention:
    """The fixture's reference config as a dew mixer."""
    return MultiHeadLatentAttention(
        emb_features=settings["hidden_size"],
        num_heads=settings["num_attention_heads"],
        max_seq_len=max_seq_len,
        q_lora_rank=settings["q_lora_rank"],
        kv_lora_rank=settings["kv_lora_rank"],
        qk_nope_head_dim=settings["qk_nope_head_dim"],
        qk_rope_head_dim=settings["qk_rope_head_dim"],
        v_head_dim=settings["v_head_dim"],
        rope_theta=float(settings["rope_theta"]),
        rope_interleave=settings.get("rope_interleave", True),
        rope_scaling=yarn_of(settings),
        norm_eps=float(settings["rms_norm_eps"]),
        attention_bias=bool(settings["attention_bias"]),
        index_topk=settings.get("index_topk"),
        index_n_heads=settings.get("index_n_heads"),
        index_head_dim=settings.get("index_head_dim"),
        kv_cache=KVCache() if kv_cache is None else kv_cache)


def block_variables(tensors: dict) -> dict:
    """Block-relative fixture tensors as the mixer's parameter tree.

    The fixtures hold one attention block's tensors under their torch
    names; a checkpoint carries them under model.layers.N.self_attn.*,
    so the test prefixes that path and runs the real weight translation.
    """
    names = {f"model.layers.0.self_attn.{name}": tensor
             for name, tensor in tensors.items()
             if name not in ("hidden", "output")}
    tree = translate_weights(names, {"tie_embeddings": False})["params"]
    return {"params": tree["layers_0"]["self_attn"]}


REFERENCE = {"mla_v3": ("V3", "DeepseekV3Config", "DeepseekV3Attention", "DeepseekV3RotaryEmbedding"),
             "mla_v3n": ("V3N", "DeepseekV3Config", "DeepseekV3Attention", "DeepseekV3RotaryEmbedding"),
             "mla_v32": ("V32", "DeepseekV32Config", "DeepseekV32Attention", "rotary32")}
"""Each fixture's reference: its config's fields, config class, block class and rotary class, by
their names in tools/mla_reference.py."""


def reference_block(name: str, wide: bool = False):
    """The fixture's transformers block and rotary embedding, its weights the fixture's; built in
    float64, every float32 pin widened (`float64`), where `wide`."""
    from _dew_torch.precision import float64

    fields, config, block, rotary = (getattr(GENERATOR, part) for part in REFERENCE[name])
    weights = {key: torch.from_numpy(value) for key, value in fixture(name).items()
               if key not in ("hidden", "output")}
    with float64() if wide else contextlib.nullcontext():
        settings = config(**fields, attn_implementation="eager")
        built = block(settings, layer_idx=0)
        built.load_state_dict(weights)
        return built.eval(), rotary(settings)


def boundary_gap(name: str, hidden: np.ndarray) -> float:
    """The smallest margin, over every query, of the reference's top-k (modeling_deepseek_v32.py,
    `DeepseekV32Indexer.forward`, replayed) in its scores' units (`indexer_margins`): the gap between
    its last selected index score and its best rejected one, or at an exact zero tie, how near zero
    a tied key's best head agreement sits. A query that sees no more keys than the budget has no
    margin to keep."""
    from transformers.models.deepseek_v32.modeling_deepseek_v32 import apply_rotary_pos_emb

    block, rotary = reference_block(name)
    indexer = block.indexer
    with torch.no_grad():
        states = torch.from_numpy(hidden)
        batch, length = states.shape[:2]
        positions = torch.arange(length).unsqueeze(0).expand(batch, length)
        cos, sin = rotary(states, positions)
        query = indexer.wq_b(block.q_a_layernorm(block.q_a_proj(states))).view(
            batch, length, indexer.n_heads, indexer.head_dim)
        rope = [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim]
        q_rot, q_pass = torch.split(query, rope, dim=-1)
        k_rot, k_pass = torch.split(indexer.k_norm(indexer.wk(states)).unsqueeze(2), rope, dim=-1)
        q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
        query, keys = torch.cat([q_rot, q_pass], dim=-1), torch.cat([k_rot, k_pass], dim=-1).squeeze(2)
        agreements = (torch.matmul(query.float(), keys.transpose(-1, -2).float().unsqueeze(1))
                      * indexer.softmax_scale)
        weights = indexer.weights_proj(states).float() * indexer.n_heads ** -0.5
        index = torch.matmul(weights.unsqueeze(-2), torch.relu(agreements)).squeeze(-2)
        seen = torch.arange(length)[None, None, :] <= positions[:, :, None]
    return float(np.min(indexer_margins(index.numpy(), agreements.numpy(), seen.numpy(), indexer.index_topk,
                                        relative=False)))


def block_draw(name: str):
    """Check 1's draw for a block: a seed's hidden states and cotangent, rows LENGTH tokens long, for the
    V3.2 block the first of the seed's candidates its reference selects by more than MARGIN
    (`boundary_gap`)."""
    shape = (CONFIG["batch"], LENGTH, CONFIG["v3"]["hidden_size"])

    def draw(seed):
        for attempt in range(64):
            rng = np.random.default_rng([seed, attempt])
            hidden = rng.standard_normal(shape).astype(np.float32)
            if name != "mla_v32" or boundary_gap(name, hidden) > MARGIN:
                return hidden, rng.standard_normal(shape).astype(np.float32)
        raise AssertionError(f"no candidate of seed {seed} has its selection decided by {MARGIN}")
    return draw


def decode_loop(module, variables, tokens):
    """One-token steps through the decode cache, the sampler's decode protocol (`decode_through`)."""
    return decode_through(module, {"params": variables["params"]}, tokens, prefill=1)[0]


SETTINGS = {"mla_v3": "v3", "mla_v3n": "v3n", "mla_v32": "v32"}


@attending("reference")
# Each layer unquantized and V3 in each format (int8 unrotates its latent before expanding it, float8 has no
# rotation); V3.2 (its index keys beside the latent, the query rotated) in int8.
@pytest.mark.parametrize(("name", "quantized"), [("mla_v3", None), ("mla_v3", "int8"),
                                                 ("mla_v3", "float8_e4m3fn"), ("mla_v32", None),
                                                 ("mla_v32", "int8")])
def test_a_paged_latent_cache_decodes_what_the_compact_cache_decodes(name, quantized):
    """A latent attention's cache takes the layer's layout: paged, it keeps every slot bit for bit as the
    compact cache keeps it at the same format, values moved without arithmetic, and decodes each step on
    par with the compact cache (check 1) from the float64 decode, the two being two computations, which XLA
    fuses apart (the page gather into the products, ledger 3178); full precision or quantized, over the
    latents (V3) and over the expanded keys the indexer selects among (V3.2), the quantized keys read back
    in the basis their queries or their expansion take."""
    settings = CONFIG[SETTINGS[name]]
    variables = block_variables(fixture(name))
    paged, compact = (mla_module(settings, kv_cache=layout)
                      for layout in (KVCache(quantized=quantized, page_size=4), KVCache(quantized=quantized)))
    caches = jax.jit(lambda variables, hidden: [
        decode_through(module, {"params": variables["params"]}, hidden, prefill=1)[2]
        for module in (paged, compact)])(variables, block_draw(name)(0)[0])
    held, rows = (kept_by_slot(cache) for cache in caches)
    assert held.keys() == rows.keys()
    for path, kept in held.items():
        np.testing.assert_array_equal(kept, rows[path], err_msg="/".join(path))

    def decoded(module):
        return jax.jit(lambda hidden: decode_loop(module, variables, hidden))

    def draw(seed):
        return (block_draw(name)(seed)[0],)

    def truth(hidden):
        # The float64 decode: each position as the block's whole pass computes it, over the keys a quantized
        # cache reads back dequantized in their own basis.
        if quantized is None:
            return compact.apply(widened(variables), hidden)
        return uncached_dequantized_steps(compact, widened(variables), hidden, quantized)

    assert_as_exact(decoded(paged), dew_path(decoded(compact)), draw, f"{name} {quantized} paged decode",
                    seeds=SEEDS["paged decode"], truth_fn=truth)


def uncached_dequantized_steps(module, variables, hidden, quantized: str):
    """The block's per-step outputs over `hidden` with no cache: every position's projections
    computed once, its latents (dense) or expanded keys and values (sparse) replaced by their
    dequantized-in-own-basis selves, and each step's query attending the slots up to its own in
    a cache-shaped row, so a cached decode is held to a computation that never enters the
    stored basis."""
    def steps(m, x):
        batch, length, _ = x.shape
        capacity = m.max_seq_len
        place = down_projection(x, (m.q_lora_rank or 0) + m.kv_lora_rank + m.qk_rope_head_dim)
        queries, q_resid, gate = m._queries(x, place)
        # What the output gate reads, as the block's call hands it on (`_output`).
        gating = x if gate is None else gate
        latent, rot = m._latents(x, place)
        q_pass, q_rot = jnp.split(queries, [m.qk_nope_head_dim], axis=-1)
        q_rot, rot, freqs_cos, freqs_sin = m._rotated(q_rot, rot, jnp.arange(length))
        query = m._scaled_query(q_pass, q_rot)
        slots = jnp.arange(capacity)

        def slotted(values):
            """`values` [B, length, ...] in `capacity` slots, zero past them, as an unwritten
            cache slot reads."""
            return jnp.pad(values, ((0, 0), (0, capacity - length)) + ((0, 0),) * (values.ndim - 2))

        if m.sparse:
            key, value = m._expand(latent, rot)
            held = (slotted(dequantized_in_own_basis(key, quantized, keys=True)),
                    slotted(dequantized_in_own_basis(value, quantized, keys=False)))
            index_keys = (m._rotated_index_keys(m._index_keys(x, jnp.ones(x.shape[:2], bool)),
                                                freqs_cos, freqs_sin) if m.indexed else None)
            keep = jnp.broadcast_to(slots[None, None, :length] <= jnp.arange(length)[None, :, None],
                                    (batch, length, length))
            selection, _ = m._selection(x, q_resid, index_keys, keep, freqs_cos, freqs_sin,
                                         MixerCall(), jnp.ones(x.shape[:2], bool),
                                         slots=jnp.arange(length))
            visible = ((selection[..., None] == slots) & (selection[..., None] >= 0)).any(axis=-2)
        else:
            held = (slotted(dequantized_in_own_basis(latent, quantized, keys=True)),
                    slotted(dequantized_in_own_basis(rot, quantized, keys=False)))
            visible = jnp.broadcast_to(slots[None, None, :] <= jnp.arange(length)[None, :, None],
                                        (batch, length, capacity))
        outputs = []
        for step in range(length):
            written = (slots <= step).reshape((1, capacity) + (1,) * (held[0].ndim - 2))
            first, second = (jnp.where(written, part, 0) for part in held)
            key, value = (first, second) if m.sparse else m._expand(first, second)
            outputs.append(m._attend(query[:, step:step + 1], key, value, gating[:, step:step + 1],
                                     visible[:, None, step:step + 1], chosen_attention()))
        return jnp.concatenate(outputs, axis=1)

    return module.apply(variables, hidden, method=lambda m, x: steps(m, x))


# --------------------------------------------------------------------------
# The kernel the head widths select
# --------------------------------------------------------------------------


def mla_record(settings: dict) -> dict:
    """The fixture's reference config as the `mla` kind's record."""
    return {
        "class": "mla", "fields": {
        "q_lora_rank": settings["q_lora_rank"],
        "kv_lora_rank": settings["kv_lora_rank"],
        "qk_nope_head_dim": settings["qk_nope_head_dim"],
        "qk_rope_head_dim": settings["qk_rope_head_dim"],
        "v_head_dim": settings["v_head_dim"],
        "rope_interleave": settings.get("rope_interleave", True),
        "index_topk": settings.get("index_topk"),
        "index_n_heads": settings.get("index_n_heads"),
        "index_head_dim": settings.get("index_head_dim"),
    }}


def mla_model(settings: dict, **overrides) -> CausalTransformer:
    """A one-layer decoder whose mixer is the fixture's block."""
    fields = {
        "vocab_size": 37, "emb_features": settings["hidden_size"], "num_layers": 1,
        "num_heads": settings["num_attention_heads"],
        "head_dim": settings["qk_nope_head_dim"] + settings["qk_rope_head_dim"],
        "mlp_features": 48, "max_seq_len": 64, "rope_theta": float(settings["rope_theta"]),
        "rope_scaling": yarn_record(settings["rope_scaling"], "rope_scaling",
                                    int(settings["max_position_embeddings"])),
        "norm_eps": float(settings["rms_norm_eps"]), "qk_norm": False,
        "attention_bias": bool(settings["attention_bias"]),
        "mixer": mla_record(settings)}
    return CausalTransformer(**{**fields, **overrides})


@attending("reference")
@pytest.mark.parametrize("name", ["mla_v3", "mla_v32"])
def test_a_decoder_on_the_mla_kind_runs_the_reference_block(name):
    """The kind lands the block at layers_0/self_attn with the translated
    tree's names, and there it computes what the standalone block does on
    the same weights, bit for bit, so it is on par with the reference where
    the standalone block is.
    """
    settings = CONFIG[SETTINGS[name]]
    tensors = fixture(name)
    model = mla_model(settings)
    tokens = jnp.zeros((2, 7), jnp.int32)
    variables = initialized(model, tokens)
    translated = block_variables(tensors)["params"]
    layer = variables["params"]["layers_0"]
    assert jax.tree_util.tree_structure(layer["self_attn"]) == (
        jax.tree_util.tree_structure(translated))
    variables = {**variables, "params": {
        **variables["params"],
        "layers_0": {**layer, "self_attn": translated}}}
    hidden = jnp.asarray(tensors["hidden"])
    inside = model.apply(
        variables, hidden, method=lambda m, x: m.layers[0].self_attn(x))
    standalone = mla_module(settings).apply(block_variables(tensors), hidden)
    assert jnp.array_equal(inside, standalone)
    # Its shape alone, traced: run op by op, the forward compiled each of its primitives apart.
    logits = jax.eval_shape(model.apply, variables, jnp.arange(14, dtype=jnp.int32).reshape(2, 7))
    assert logits.shape == (2, 7, 37)


# --------------------------------------------------------------------------
# The stack on the mesh
# --------------------------------------------------------------------------

TINY_SHARD = 256
"""The architecture sweep's threshold: these models hold thousands of
parameters, orders below the production shard threshold."""


def deepseek_stack() -> CausalTransformer:
    """DeepSeek V3.2 at toy width: the sparse mla mixer on both layers, the
    second layer routed with the balancing bias, the group limit and a
    shared expert; the architecture sweep trains the same case."""
    return CausalTransformer(
        vocab_size=64, emb_features=32, num_layers=2, num_heads=2,
        head_dim=16, mlp_features=64, max_seq_len=16,
        mixer={"class": "mla", "fields": {"q_lora_rank": 8, "kv_lora_rank": 8,
               "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
               "index_topk": 4, "index_n_heads": 2, "index_head_dim": 16}},
        mixture={"experts": 8, "top_k": 2, "layers": (1,),
                 "score_function": "sigmoid", "groups": 4, "groups_per_token": 2,
                 "bias": True, "expert_features": 16, "shared_features": 16})


def token_batches():
    rng = np.random.default_rng(0)
    while True:
        yield {"text": rng.integers(0, 64, size=(8, 17)).astype(np.int32)}


@pytest.mark.mesh
@pytest.mark.parametrize("fsdp,expert", [(2, 1), (2, 2)])
def test_the_deepseek_stack_fits_on_the_mesh(fsdp, expert):
    """Two steps through the trainer on the simulated eight devices, with
    the parameters two ways over fsdp and, in the second case, the experts
    two ways over the expert axis as well. The loss is finite and falls, the
    balancing bias moves, and the layout check passes: every rank two or
    more parameter of the mixer, the indexer and the experts is placed by
    its declaration, so nothing above the shard threshold stays replicated.
    The expert axis and fsdp together split the experts apart, each device holding
    its experts whole, and the expert axis stores the dense weights in shares with
    fsdp (`placement.STATE_AXES`); with no expert axis, fsdp splits the experts
    apart alone (`mesh.DEFAULT_RULES`)."""
    model = deepseek_stack()
    tracker = RecordingTracker()
    trainer = Trainer(
        LMObjective(model, 16, balance=ExpertBalance(balance_rate=0.01)), optax.adam(1e-3),
        key=jax.random.key(0), mesh=MeshSpec(fsdp=fsdp, expert=expert),
        advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)), tracker=tracker)

    state = trainer.fit(Loader(lambda partition: token_batches(), None, batch=8, records=None),
                        steps=2, log_every=1)

    assert dict(trainer.device_mesh.shape) == {
        "diloco": 1, "data": 8 // (fsdp * expert), "expert": expert, "fsdp": fsdp,
        "tensor": 1, "sequence": 1, "stage": 1}
    losses = [scalars["train/loss"] for _, scalars in tracker.scalars if "train/loss" in scalars]
    assert len(losses) == 2 and all(np.isfinite(losses)), losses
    assert losses[1] < losses[0], losses
    bias = state.variables["moe"]["layers_1"]["mlp"]["gate"]["e_score_correction_bias"]
    assert np.any(np.asarray(bias) != 0), "the bias never moved"
    attention = state.variables["params"]["layers_0"]["self_attn"]
    experts = state.variables["params"]["layers_1"]["mlp"]["experts"]
    stored = ("expert", "fsdp") if expert > 1 else "fsdp"
    assert attention["kv_b_proj"]["kernel"].sharding.spec == P(stored)
    assert attention["indexer"]["wq_b"]["kernel"].sharding.spec == P(stored)
    assert experts["gate_proj"]["kernel"].sharding.spec == P(stored)
    abstract = nn.unbox(jax.eval_shape(
        model.init, jax.random.key(0), jnp.ones((1, 16), jnp.int32)))
    shardings = trainer.layout.shardings(trainer.device_mesh, abstract)
    trainer.layout.check(abstract["params"], shardings["params"], trainer.device_mesh)


# --------------------------------------------------------------------------
# Dense MLA reads the shared attention core's visibility descriptors
# --------------------------------------------------------------------------


@attending("reference")
@pytest.mark.parametrize("scaling", [
    RopeScaling(factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=4),
    LongRopeScaling(short_factor=(1.0, 1.5, 2.0, 2.5), long_factor=(3.0, 4.0, 5.0, 6.0),
                    original_max_position_embeddings=4)], ids=["llama3", "longrope"])
def test_the_mla_kind_rotates_by_the_models_rope_scaling(scaling):
    """A model's Llama 3.1 or LongRoPE scaling reaches its latent attention as
    it reaches its ordinary attention (`MixerContext.rope_scaling`): the
    kind's layer computes, bit for bit, what the standalone block given that
    scaling computes, where a kind that forwarded YaRN alone rotated at the
    plain frequencies (audit NN-04). The seven positions pass LongRoPE's four,
    so it reads its long factors."""
    settings = CONFIG["v3"]
    tensors = fixture("mla_v3")
    model = mla_model(settings, rope_scaling=scaling)
    variables = initialized(model, jnp.zeros((2, 7), jnp.int32))
    layer = variables["params"]["layers_0"]
    variables = {**variables, "params": {
        **variables["params"], "layers_0": {**layer, "self_attn": block_variables(tensors)["params"]}}}
    hidden = jnp.asarray(tensors["hidden"])
    inside = model.apply(variables, hidden, method=lambda m, x: m.layers[0].self_attn(x))
    standalone = mla_module(settings).clone(rope_scaling=scaling).apply(block_variables(tensors), hidden)
    np.testing.assert_array_equal(inside, standalone)


@pytest.mark.parametrize("target", ["sm90", "sm100"])
def test_a_latent_calls_narrower_values_take_rimes_launches_at_their_own_width(target):
    """A latent attention's call (DeepSeek's heads: queries and keys 192 wide, values 128) with its gradients,
    lowered for `target`'s GPU with Rime's attention named: Rime's plan takes it at its values' width
    (`AttentionCase.value_dim`), its launches writing the output and the values' gradient 128 wide beside the
    queries' and keys' 192, none of them padded to the keys' width."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    query, key, value = (jax.ShapeDtypeStruct(shape, jnp.bfloat16)
                         for shape in ((1, 256, 4, 192), (1, 256, 2, 192), (1, 256, 2, 128)))

    def step(query, key, value):
        out, pull = jax.vjp(lambda q, k, v: scaled_dot_product_attention(
            q, k, v, implementation="rime", causal=True), query, key, value)
        return out, pull(out)

    with generation.assumed(target):
        lowered = jax.jit(step).trace(query, key, value).lower(lowering_platforms=("cuda",))
    launches = [call for call in kernel_calls(lowered) if call.kind == "rime" and call.name == "attention"]
    written = {shape[-1] for call in launches for shape, _ in call.signature[1] if len(shape) == 4}
    assert written == {128, 192}, [call.signature for call in launches]
