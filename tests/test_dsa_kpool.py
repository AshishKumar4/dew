"""K-pool sparse attention against transformers 5.16.1's `Glm5NextTextAttention`.

The reference block runs live here on random weights (tools/hf_reference.py's
`scatter_weights`), a tiny NoPE config with pools of two keys and a budget of
two pools, over eleven tokens so the tail alternates between empty and one
token, one row of the batch left-padded through the attention mask. Dew's block,
its gradients and its decode are on par with the reference's fp32 from the
reference run in float64 over drawn inputs (check 1, tests/reference_error.py),
on the valid rows; a decode step that recomputes what a cached selection
holds is the same program on the same values, to the bit, and a different
program for the same result (a reordered batch, a cache that never held a
selection) on par by check 1.

The indexer's scores are relu'd sums, so two pools tie at exactly zero
often; the reference's `topk` and `jax.lax.top_k` break such a tie
differently, which is not a port error, and a selection decided within
rounding could pick other pools in float64. A draw (`drawn`) keeps only
inputs at which the reference's own scores decide every valid query's
selection by more than MARGIN (`boundary_gap`), so a failure here is a
difference in the math and not in a tie-break.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from flax import linen as nn
from model_support import compiled_init
from reference_error import assert_as_exact, dew_path, widened
from selection_margins import indexer_margins
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextAttention

from dew.layout import coordinates
from dew.nn.dsa_kpool import KPoolSparseAttention, KPoolSparseAttentionMixer
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.mixers import MixerContext
from tools.hf_reference import scatter_weights

B, S, E, H = 2, 11, 32, 4
PADDED = 3
"""Leading slots of the second row the attention mask marks as padding."""

SETTINGS = {
    "q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "v_head_dim": 8,
    "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4, "index_kpool": 2,
    "index_kpool_always_select_tail": True}


def reference_block(attention_bias: bool = False) -> Glm5NextTextAttention:
    # The module's SETTINGS, spelled out: the typed config takes no dict.
    config = Glm5NextTextConfig(
        vocab_size=64, hidden_size=E, intermediate_size=32, moe_intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=H, num_key_value_heads=H, n_routed_experts=4, num_experts_per_tok=2,
        q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=0, v_head_dim=8,
        index_n_heads=2, index_head_dim=8, index_topk=4, index_kpool=2, index_kpool_always_select_tail=True,
        layer_types=["deepseek_sparse_attention"], indexer_types=["full"], mlp_layer_types=["dense"],
        rms_norm_eps=1e-5, attention_bias=attention_bias)
    config._attn_implementation = "eager"
    block = Glm5NextTextAttention(config, 0)
    scatter_weights(block)
    return block.eval()


def module(max_seq_len: int = 16, attention_bias: bool = False, **overrides) -> KPoolSparseAttention:
    return KPoolSparseAttention(
        emb_features=E, num_heads=H, max_seq_len=max_seq_len, qk_rope_head_dim=0, norm_eps=1e-5,
        scale_after_cast=True,
        attention_bias=attention_bias, **{**SETTINGS, **overrides})


def dew_leaf(name: str) -> tuple[str, bool]:
    """A torch parameter name as the module's leaf path and whether the
    tensor transposes: `[out, in]` linear weights become kernels, norm
    weights scales, biases and the compression tables stay as they are."""
    parts = name.split('.')
    if parts[-1] == 'weight' and parts[-2] in ('q_a_layernorm', 'kv_a_layernorm', 'k_norm'):
        return '.'.join([*parts[:-1], 'scale']), False
    if parts[-1] == 'weight':
        return '.'.join([*parts[:-1], 'kernel']), True
    return name, False


def translated(block: Glm5NextTextAttention) -> dict:
    """The block's tensors as the module's parameter tree."""
    tree: dict = {}
    for name, tensor in block.state_dict().items():
        leaf, transpose = dew_leaf(name)
        array = tensor.detach().numpy()
        parts = leaf.split('.')
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = jnp.asarray(array.T if transpose else array)
    return {'params': tree}


def inputs(seed: int = 0):
    hidden = np.random.RandomState(seed).randn(B, S, E).astype(np.float32)
    valid = np.ones((B, S), bool)
    valid[1, :PADDED] = False
    return hidden, valid


MARGIN = 1e-3
"""The least selection margin a draw admits (`boundary_gap`): four orders above the scores' fp32
rounding, so float64 and fp32 select the same pools."""

SEEDS = {'output': 8, 'biased': 8, 'dense': 8, 'gradients': 64, 'parallel': 8, 'decode': 8,
         'padded decode': 8, 'hole': 8, 'gated layer': 8, 'ordinary step': 32, 'reordered draft': 32,
         'parallel chain': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


def drawn(block, padded: bool = True, cotangent: bool = False):
    """Check 1's draw at `block`'s weights: a seed's hidden states and validity (`inputs`, all valid
    unless `padded`), and with `cotangent` a readout of the valid rows drawn apart from them, from the
    first of the seed's candidates whose every valid query's selection the reference decides by more
    than MARGIN. The candidates are inputs' seeds past 0, which the file's fixed cases read."""
    def draw(seed):
        for attempt in range(64):
            index = 1 + 64 * seed + attempt
            hidden, valid = inputs(index)
            valid = valid if padded else np.ones_like(valid)
            if boundary_gap(block, torch.from_numpy(hidden), torch.from_numpy(valid)) > MARGIN:
                if not cotangent:
                    return hidden, valid
                readout = np.random.default_rng([0x5EAD, index]).standard_normal((B, S, E), np.float32)
                readout = readout * valid[..., None]
                return hidden, valid, readout
        raise AssertionError(f"no candidate of seed {seed} has its selection decided by {MARGIN}")
    return draw


def call(valid):
    return MixerCall(AttentionMetadata(coordinates=coordinates(valid=valid)))


def boundary_gap(block: Glm5NextTextAttention, hidden: torch.Tensor, valid: torch.Tensor) -> float:
    """The smallest margin, over the valid queries, of the reference's pool selection
    (modeling_glm5_next.py:797-847 replayed) in its scores' units (`indexer_margins`): the gap
    between the last selected pool's score and the best rejected one; a tie, which the reference's
    topk breaks as it likes, has none."""
    indexer, q_a_proj, q_a_layernorm = block.indexer, block.q_a_proj, block.q_a_layernorm
    assert indexer is not None and q_a_proj is not None and q_a_layernorm is not None
    with torch.no_grad():
        q_resid = q_a_layernorm(q_a_proj(hidden))
        query = indexer.wq_b(q_resid).view(B, S, -1, indexer.head_dim)
        packed = torch.cat([indexer.k_norm(indexer.wk(hidden)),
                            F.linear(hidden, indexer.index_kpool_compress_gate),
                            valid.to(hidden.dtype)[..., None]], dim=-1)
        pool_keys, pool_indices, pool_valid = indexer.get_pooled_states(packed)
        agreements = (torch.matmul(query.float(), pool_keys.transpose(-1, -2).float().unsqueeze(1))
                      * indexer.softmax_scale)
        weights = indexer.weights_proj(hidden).float() * indexer.n_heads ** -0.5
        index_scores = torch.matmul(weights.unsqueeze(-2), F.relu(agreements)).squeeze(-2)
        slots = torch.arange(S)
        visible = (slots[None, None, :] <= slots[None, :, None]) & valid[:, None, :]
        pool_end = pool_indices[..., -1].clamp(0, S - 1)
        candidates = visible.gather(-1, pool_end[:, None, :].expand(B, S, -1)) & pool_valid[:, None]
    # The reference's torch topk orders equal scores as it likes, so a tie is no margin here.
    margins = indexer_margins(index_scores.numpy(), agreements.numpy(), candidates.numpy(),
                              indexer.index_topk // indexer.index_kpool, relative=False, stable=False)
    return float(margins[valid.numpy()].min())


def test_decode_cache_preserves_the_expanded_projection_storage_dtype():
    """A promoted KV projection stores its actual keys and values, even when the preceding
    latent norm computes in a narrower dtype."""
    with jax.enable_x64(new_val=True):
        hidden, _ = inputs()
        block = module()
        variables = nn.unbox(compiled_init(block, jax.random.key(91), jnp.asarray(hidden)))
        projection = variables["params"]["kv_b_proj"]
        projection["kernel"] = projection["kernel"].astype(jnp.float64)
        _, state = block.apply(variables, jnp.asarray(hidden[:, :1]), MixerCall(decode=True),
                               mutable=["cache"])
        assert state["cache"]["cached_key"].dtype == jnp.float64
        assert state["cache"]["cached_value"].dtype == jnp.float64


def test_a_gated_layer_gates_its_heads_context_as_latent_attention_does():
    """K-pool attention takes the latent attention's output gate, a layer's
    `output_gate` as its kind builds it: the gated layer's output is on par
    (check 1) with o_proj over the ungated heads' context times
    sigmoid(g_proj(x)), each projection a plain Dense of the layer's kernels,
    its truth that composition in float64. The heads' context is the ungated
    layer's output through an identity o_proj."""
    gated, plain = (KPoolSparseAttentionMixer(**SETTINGS).build(MixerContext(
        emb_features=E, num_heads=H, num_kv_heads=H, head_dim=8, max_seq_len=16, norm_eps=1e-5,
        scale_after_cast=True, output_gate=gate))(name="self_attn") for gate in (True, False))
    params = nn.unbox(gated.init(jax.random.key(0), inputs()[0]))["params"]
    width = H * SETTINGS["v_head_dim"]
    assert width == E, "an identity o_proj reads the heads' context back"

    def dense(kernel, x):
        return nn.Dense(kernel.shape[1], use_bias=False).apply({"params": {"kernel": kernel}}, x)

    def composed(params, hidden):
        ungated = {name: leaf for name, leaf in params.items() if name != "g_proj"}
        context = plain.apply({"params": {**ungated, "o_proj": {"kernel": jnp.eye(width)}}}, hidden)
        gate = jax.nn.sigmoid(dense(params["g_proj"]["kernel"], hidden))
        return dense(params["o_proj"]["kernel"], context * gate)

    assert_as_exact(jax.jit(partial(gated.apply, {"params": params})), jax.jit(partial(composed, params)),
                    lambda seed: inputs(1 + seed)[:1], 'gated layer', seeds=SEEDS['gated layer'],
                    truth_fn=partial(composed, widened(params)))


def selection_step(block, variables, cache, x, valid, phase):
    return jax.jit(lambda state, values, active: block.apply(
        {**variables, "cache": state}, values,
        MixerCall(AttentionMetadata(coordinates=coordinates(valid=active)), decode=True),
        prediction_phase=phase, mutable=["cache"]))(cache, x, valid)


def drafts(block, variables, hidden, valid):
    """The caches of a prediction chain on `hidden` and `valid`: allocated, extended over five tokens
    (the seed), drafted at the sixth with the second row's seed cleared, and drafted again at the
    seventh."""
    x, active = jnp.asarray(hidden), jnp.asarray(valid)
    _, allocated = block.apply(variables, x[:, :1], MixerCall(decode=True),
                               prediction_phase="extend", mutable=["cache"])
    _, extended = selection_step(block, variables, allocated["cache"], x[:, :5], active[:, :5], "extend")
    seed = extended["cache"]
    mixed = {**seed, "selection_position": seed["selection_position"].at[1].set(-1)}
    _, drafted = selection_step(block, variables, mixed, x[:, 5:6], active[:, 5:6], "draft")
    _, next_draft = selection_step(block, variables, drafted["cache"], x[:, 6:7], active[:, 6:7], "draft")
    return allocated["cache"], seed, drafted["cache"], next_draft["cache"]


def test_a_parallel_prediction_mixer_hands_its_kpool_branch_the_chains_phases():
    """A parallel prediction mixer (`dew.nn.mixers.parallel`, a k-pool beside Mamba-2, each scaled in and
    out) through a prediction chain, allocated and extended over five tokens, then drafted at the sixth and
    the seventh: its k-pool branch takes each call's phase, sharing its seeded selection through the drafts,
    and its Mamba-2 branch its ordinary decode steps; each call's output is the two branches' run apart
    through the same calls, scaled and summed, on par from that sum's float64 truth over drawn hidden
    states (check 1; ledger 3575)."""
    from dew.nn.mixers.mamba2 import Mamba2Mixer
    from dew.nn.mixers.parallel import ParallelMixers
    from dew.nn.precision import scaled

    kpool = partial(KPoolSparseAttention, emb_features=E, num_heads=H, max_seq_len=16, qk_rope_head_dim=0,
                    norm_eps=1e-5, scale_after_cast=True, **SETTINGS)
    mamba = Mamba2Mixer(num_heads=4, head_dim=8, state_size=8, n_groups=1, chunk_size=4).build(
        MixerContext(E, H, H, 8, 16))
    parallel = ParallelMixers(branches=(("kpool", kpool, 1.0, 0.5, True),
                                        ("mamba", mamba, 0.75, 1.25, False)))
    hidden, _ = inputs()
    mamba_params = compiled_init(parallel, jax.random.key(3), jnp.asarray(hidden)[:, :4])["params"]["mamba"]
    variables = {"params": {"kpool": translated(reference_block())["params"], "mamba": mamba_params}}
    calls = [(slice(0, 5), "extend"), (slice(5, 6), "draft"), (slice(6, 7), "draft")]

    def chain(module, variables, hidden, valid, phased: bool, into: float = 1.0):
        """The module's outputs at each call of the chain over `hidden` times `into`, its cache allocated
        first as `drafts` does."""
        read = scaled(hidden, into)

        def step(cache, span, phase):
            options = {"prediction_phase": phase} if phased else {}
            call = MixerCall(AttentionMetadata(coordinates=coordinates(valid=valid[:, span])), decode=True)
            return module.apply({**variables, "cache": cache}, read[:, span], call, mutable=["cache"],
                                **options)

        _, allocated = module.apply(variables, read[:, :1], MixerCall(decode=True), mutable=["cache"],
                                    **({"prediction_phase": "extend"} if phased else {}))
        cache, outputs = allocated["cache"], {}
        for span, phase in calls:
            out, held = step(cache, span, phase)
            cache = held["cache"]
            outputs[f"call {span.start}"] = out
        return outputs

    def apart(dtype):
        """The branches run apart at `dtype`, each scaled in and out as the mixer scales it, and summed."""
        def run(variables, hidden, valid):
            attended = chain(kpool(dtype=dtype), {"params": variables["params"]["kpool"]}, hidden, valid,
                             phased=True)
            scanned = chain(mamba(dtype=dtype), {"params": variables["params"]["mamba"]}, hidden, valid,
                            phased=False, into=0.75)
            return {name: scaled(attended[name], 0.5) + scaled(scanned[name], 1.25) for name in attended}
        return jax.jit(run)

    def draw(seed):
        hidden, valid = inputs(1 + seed)
        return variables, hidden, valid

    together = jax.jit(lambda variables, hidden, valid: chain(parallel, variables, hidden, valid,
                                                             phased=True))
    assert_as_exact(together, dew_path(apart(jnp.float32)), draw, 'parallel prediction chain',
                    seeds=SEEDS['parallel chain'], truth_fn=apart(jnp.float64))
