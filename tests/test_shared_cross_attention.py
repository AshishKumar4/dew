"""Cross-attention through each layer's own attention (`dew.nn.cross_attention.SharedCrossAttention`):
the layer reads the conditioning sequence with its own query, key, value and output projections and
norms, and joins the read through one tanh gate, the only weight the form adds."""

import dataclasses
import json
import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import attending, flat_tree, unrolled
from reference_error import assert_as_exact
from run_kinds import stated
from test_cross_attention import MODEL, SEQ, VOCAB, B, _without_blocks, logits, model_draw

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.cross_attention import SharedCrossAttention
from dew.nn.deepseek_v4 import DeepseekV4Mixer
from dew.nn.dsa_kpool import KPoolSparseAttentionMixer
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS
from dew.nn.mixer_base import MixerContext
from dew.nn.mla import MLAMixer

SHARED = SharedCrossAttention(layer_ids=(0, 2), context_length=6)
UNNORMED = MODEL.clone(qk_norm=False)

SHARED_SEEDS = {"shared fresh": 8, "shared idefics": 8, "shared decode": 8, "shared scan": 8,
                "alternating scan": 8, "context read mla": 8, "context read kpool": 8,
                "context read v4": 8, "context read normed after rotation": 8}
"""Check 1's declared seeds for each site of the file, sized paired by `seeds_for` on armada at
57359d708 (job IGXSIZE) and, for the IDEFICS read and the alternating scan, at 0268ed035 (IGXSIZE3)."""


SHARED_UNNORMED = UNNORMED.clone(cross_attention=SHARED)


def read(model: CausalTransformer, held=lambda variables: variables):
    """`model`'s logits over a draw reading its context and their pullback into the context under the
    draw's cotangent, from its variables as `held` gives them, compiled."""
    run = logits(model)

    @jax.jit
    def pulled(variables, ids, context, lengths, cotangent):
        out, pull = jax.vjp(lambda context: run(held(variables), ids, context, lengths), context)
        return out, *pull(cotangent)
    return pulled


@attending("reference")
def test_a_frozen_trunk_counts_no_weight_gradient_for_its_reads_through_its_own_matrices():
    """Attached frozen to a source, the shared form trains its gates alone: the training count is a fully
    trained decoder's less every trunk and head matrix's weight gradient and the weight gradient of the
    reads' own projections (`held_cross_flops`), each a frozen layer's own matrix (row 2413)."""
    from test_cross_attention import LLAMA

    from dew.interop.pretrained import Pretrained
    from dew.nn.inputs import ModelInputs
    from dew.objectives.lm import LMObjective

    source = Pretrained.load(LLAMA, dtype="float32")
    attached = source.with_cross_attention(SharedCrossAttention((1,), 3), key=0)
    width = attached.model.context_width
    rng = np.random.default_rng(0)
    batch = {"text": ModelInputs(jnp.asarray(rng.integers(0, 256, (2, 8)), jnp.int32), conditioning={
        CONTEXT: jnp.asarray(rng.standard_normal((2, 3, width)), jnp.float32),
        CONTEXT_LENGTHS: jnp.asarray([3, 1], jnp.int32)})}
    frozen, trained = LMObjective(attached, 7), LMObjective(attached.model, 7)
    rows, targets = frozen.real_lengths(batch), np.full(2, 7, np.int64)
    held = attached.model.held_cross_flops(rows, np.asarray([3, 1]))
    assert held > 0
    weights = attached.model.parameter_flops(rows) + attached.model.logits_flops(targets) + held
    assert trained.training_flops(None, batch) - frozen.training_flops(None, batch) == weights


@pytest.mark.usefixtures("scanned_stacks")
def test_a_context_reads_logits_enter_the_layers_qk_clip_maxima():
    """The QK-Clip bounds the logits of a layer's own projections wherever they run: a layer that reads
    a context through them sows one maximum a head, its own sequence's or the context's, whichever is
    larger, over the keys it sees. At zero gates the reads leave every layer's own sequence as the base
    decoder's, so each layer's maxima are the base's or more, the base's alike where it reads none and
    on a row with no context, whatever its padding holds, and a context scaled up raises a reading
    layer's past them."""
    variables, ids, context, lengths = model_draw(SHARED_UNNORMED, gated=False)(2)
    base = dataclasses.replace(SHARED_UNNORMED, cross_attention=None)

    def maxima(model, variables, conditioning=None):
        # The plain loop, a layer a program, as the claims are bitwise: a scan runs the base's like
        # layers as one body, its maxima an ulp from a layer run alone (row 4100), and the reading
        # layers cannot join it.
        _, held = unrolled(model.apply)(variables, ids, conditioning=conditioning, mutable=["qk"])
        named = ((jax.tree_util.keystr(path), leaf)
                 for path, leaf in jax.tree_util.tree_leaves_with_path(held))
        return {path: np.asarray(leaf) for path, leaf in named if "['max_logits']" in path}

    own = maxima(base, _without_blocks(variables))
    plain, scaled = (maxima(SHARED_UNNORMED, variables, {CONTEXT: scale * context, CONTEXT_LENGTHS: lengths})
                     for scale in (1.0, 100.0))
    assert own and set(plain) == set(scaled) == set(own)
    for path, leaf in scaled.items():
        reads = any(f"['layers_{index}']" in path for index in SHARED.layer_ids)
        assert np.all(plain[path] >= own[path]) and np.all(leaf >= own[path]), path
        assert lengths[0] == 0
        np.testing.assert_array_equal(leaf[0], own[path][0], err_msg=path)
        if reads:
            assert np.any(leaf > own[path]), path
        else:
            np.testing.assert_array_equal(leaf, own[path], err_msg=path)
            np.testing.assert_array_equal(plain[path], own[path], err_msg=path)


LATENT_KINDS = {
    "mla": MLAMixer(q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8),
    "kpool": KPoolSparseAttentionMixer(q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=8, v_head_dim=8,
                                       index_n_heads=2, index_head_dim=8, index_topk=4, index_kpool=2,
                                       index_kpool_always_select_tail=True),
    "v4": DeepseekV4Mixer(q_lora_rank=8, o_groups=2, o_lora_rank=8, rope_head_dim=4)}
"""The attentions of their own a layer reads a context through beside the standard one (`AttendsContext`,
ledger 2418): DeepSeek V3's MLA, GLM's k-pool sparse attention, which reads a context densely as its
latent attention does, and DeepSeek V4's attention of one shared key and value head."""
CONTEXT_WIDTH = 16
WINDOWED = {"v4": 4}
"""The window a kind's layers attend over their own sequence, where every layer of it attends one."""


def context_layer(kind: str):
    """A layer of `kind`'s attention at `CONTEXT_WIDTH`, unbound."""
    return LATENT_KINDS[kind].build(MixerContext(emb_features=CONTEXT_WIDTH, num_heads=2, num_kv_heads=2,
                                                 head_dim=8, max_seq_len=16, norm_eps=1e-5,
                                                 sliding_window=WINDOWED.get(kind)))(name="self_attn")


def context_read(layer):
    """`layer`'s read of a context through its own projections (`context_query`, `context_keys`,
    `attend_context`), with its pullback into the layer's parameters, its input and the context, as
    `(variables, x, context, lengths, cotangent)`, compiled."""
    def read(module, x, context, lengths):
        query, gate = module.context_query(x)
        return module.attend_context(query, gate, *module.context_keys(context), lengths=lengths)

    @jax.jit
    def run(variables, x, context, lengths, cotangent):
        def applied(params, x, context):
            return layer.apply({**variables, "params": params}, x, context, lengths, method=read)
        out, pull = jax.vjp(applied, variables["params"], x, context)
        return out, *pull(cotangent)
    return run


def normed(h, eps, scale=1.0):
    return h * jax.lax.rsqrt(jnp.mean(h * h, -1, keepdims=True) + eps) * scale


def pulled(read):
    """`read(params, x, context, lengths)` with its pullback, as `context_read` gives them."""
    def run(variables, x, context, lengths, cotangent):
        out, pull = jax.vjp(lambda params, x, context: read(params, x, context, lengths),
                            variables["params"], x, context)
        return out, *pull(cotangent)
    return run


def latent_reference(layer):
    """A latent attention's read from its parameters, written out: the query through its latent and
    norm, the context's latent normed and expanded beside its rope head unrotated, a softmax over each
    row's real keys (its first one where it has none) at the heads' scale, the values through the output
    projection; and its pullback."""
    heads, nope, rope = layer.num_heads, layer.qk_nope_head_dim, layer.qk_rope_head_dim
    width, rank, eps = layer.v_head_dim, layer.kv_lora_rank, layer.norm_eps

    def read(params, x, context, lengths):
        batch, length, keys = x.shape[0], x.shape[1], context.shape[1]
        query = (normed(x @ params["q_a_proj"]["kernel"], eps, params["q_a_layernorm"]["scale"])
                 @ params["q_b_proj"]["kernel"]).reshape(batch, length, heads, nope + rope)
        latent, rot = jnp.split(context @ params["kv_a_proj_with_mqa"]["kernel"], [rank], axis=-1)
        kv = (normed(latent, eps, params["kv_a_layernorm"]["scale"]) @ params["kv_b_proj"]["kernel"]).reshape(
            batch, keys, heads, nope + width)
        key = jnp.concatenate([kv[..., :nope], jnp.broadcast_to(rot[:, :, None], (batch, keys, heads, rope))],
                              axis=-1)
        logits = jnp.einsum("bshd,bchd->bhsc", query, key) / math.sqrt(nope + rope)
        real = jnp.arange(keys) < jnp.maximum(lengths, 1)[:, None]
        probs = jax.nn.softmax(jnp.where(real[:, None, None], logits, -jnp.inf), axis=-1)
        attended = jnp.einsum("bhsc,bchd->bshd", probs, kv[..., nope:]).reshape(batch, length, heads * width)
        return attended @ params["o_proj"]["kernel"]
    return pulled(read)


def shared_head_reference(layer):
    """DeepSeek V4's read from its parameters, written out: the query through its latent and norm, normed
    per head without a weight where the release does, the context's one key head normed, unrotated and
    its values too, a softmax over each row's real keys (its first one where it has none) and each head's
    sink, the sink then dropped, the heads through each group's block of the output projection and the
    last; and its pullback."""
    heads, width, groups, eps = layer.num_heads, layer.head_dim, layer.o_groups, layer.norm_eps

    def read(params, x, context, lengths):
        batch, length, keys = x.shape[0], x.shape[1], context.shape[1]
        query = (normed(x @ params["q_a_proj"]["kernel"], eps, params["q_a_norm"]["scale"])
                 @ params["q_b_proj"]["kernel"]).reshape(batch, length, heads, width)
        if layer.query_norm:
            query = normed(query, eps)
        key = normed(context @ params["kv_proj"]["kernel"], eps, params["kv_norm"]["scale"])
        logits = jnp.einsum("bshd,bcd->bhsc", query, key) / math.sqrt(width)
        real = jnp.arange(keys) < jnp.maximum(lengths, 1)[:, None]
        sinks = jnp.broadcast_to(params["sinks"][None, :, None, None], (batch, heads, length, 1))
        probs = jax.nn.softmax(jnp.concatenate([jnp.where(real[:, None, None], logits, -jnp.inf), sinks], -1),
                               axis=-1)[..., :-1]
        attended = jnp.einsum("bhsc,bcd->bshd", probs, key).reshape(batch, length, groups, -1)
        mixed = jnp.einsum("bsgi,gir->bsgr", attended, params["o_a_proj"]["kernel"])
        return mixed.reshape(batch, length, -1) @ params["o_b_proj"]["kernel"]
    return pulled(read)


REFERENCES = {"mla": latent_reference, "kpool": latent_reference, "v4": shared_head_reference}


def context_draw(layer):
    """Check 1's draw for `layer`'s read: its variables, its sinks drawn away from zero where it has
    them, an input, a context, each row's real context tokens (a row of none among them) and a
    cotangent."""
    init = jax.jit(lambda *args: nn.unbox(layer.init(*args)))

    def draw(seed):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((B, SEQ, CONTEXT_WIDTH)).astype(np.float32)
        context = rng.standard_normal((B, 6, CONTEXT_WIDTH)).astype(np.float32)
        lengths = rng.integers(0, 7, B).astype(np.int32)
        lengths[0] = 0
        cotangent = rng.standard_normal((B, SEQ, CONTEXT_WIDTH)).astype(np.float32)
        drawn = init(jax.random.key(seed), jnp.asarray(x))
        variables = jax.tree_util.tree_map_with_path(
            lambda path, leaf: (rng.standard_normal(leaf.shape).astype(np.float32)
                                if path[-1].key == "sinks" else leaf), drawn)
        return variables, x, context, lengths, cotangent
    return draw


@pytest.mark.parametrize("kind", sorted(LATENT_KINDS))
def test_an_attention_of_its_own_reads_a_context_through_its_own_projections(kind):
    """A layer reads a context through its own attention where that attention is MLA's, k-pool's or V4's
    (`AttendsContext`, ledger 2418): its query as its own call projects it, the context's keys and values
    through its own projections, unrotated and uncausal, each row's real context tokens, then its output
    projection; on par with that read written out from its parameters, forward and back, from its
    float64 (check 1). A decoder of such layers takes the shared form, its gates training."""
    layer = context_layer(kind)
    assert layer.reads_context
    assert_as_exact(context_read(layer), REFERENCES[kind](layer), context_draw(layer), f"context read {kind}",
                    seeds=SHARED_SEEDS[f"context read {kind}"])
    windowed = {"full_attention": LayerKind(window=WINDOWED[kind])} if kind in WINDOWED else None
    model = CausalTransformer(vocab_size=VOCAB, emb_features=CONTEXT_WIDTH, num_layers=2, num_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16, qk_norm=False, kinds=windowed,
                              mixer=LATENT_KINDS[kind], cross_attention=SharedCrossAttention((0, 1), 6))
    ids = jnp.ones((B, SEQ), jnp.int32)
    conditioning = {CONTEXT: jnp.ones((B, 6, CONTEXT_WIDTH)), CONTEXT_LENGTHS: jnp.full((B,), 6, jnp.int32)}
    variables = nn.unbox(model.init(jax.random.key(0), ids, conditioning=conditioning))
    gradients = jax.grad(lambda params: jnp.sum(model.apply(
        {**variables, "params": params}, ids, conditioning=conditioning)))(variables["params"])
    gates = [np.asarray(leaf) for path, leaf in flat_tree(gradients).items() if "alpha_" in path]
    assert len(gates) == 2 and all(np.isfinite(gate).all() and np.all(gate != 0) for gate in gates)


HF = Path(__file__).parent / "fixtures" / "hf"


def with_a_tokenizer(fixture: Path, release: Path) -> Path:
    """`fixture`, a release that holds no tokenizer, at `release` with the tiny Qwen's: each tensor indexed
    by token id (its token tables, a hash router's expert ids) widened to the tokenizer's vocabulary by
    repeating its own rows, so every id the tokenizer gives reads one of the release's own."""
    from safetensors.numpy import load_file, save_file

    qwen = HF / "qwen38-dense-tiny"
    config = json.loads((fixture / "config.json").read_text())
    stored = config["vocab_size"]
    vocabulary = json.loads((qwen / "config.json").read_text())["text_config"]["vocab_size"]
    release.mkdir()
    tensors = load_file(fixture / "model.safetensors")
    save_file({name: np.concatenate([tensor, tensor[:vocabulary - stored]]) if tensor.shape[:1] == (stored,)
               else tensor for name, tensor in tensors.items()}, release / "model.safetensors",
              metadata={"format": "pt"})
    (release / "config.json").write_text(json.dumps({**config, "vocab_size": vocabulary}))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(qwen / name, release / name)
    return release


@pytest.mark.parametrize("fixture", ["deepseek-v3-tiny", "deepseek-v4-tiny"])
def test_a_decision_run_reads_its_context_through_a_deepseek_backbones_own_attention(tmp_path, fixture):
    """A decision run in the shared form (`--context.form shared`) over a DeepSeek V3 release (MLA) and a
    V4 one reads its rows' context, each question and its lettered options, through the context layer's
    own attention behind the gate it adds (ledger 2678): parsed from the command line, it trains two
    steps, its loss finite and the gate moved off zero, the context's signal reaching it."""
    from test_decision_letters_context import LABELS, SEGMENTS, examples

    from dew.data import Memory
    from dew.decision import Segment, decisions
    from dew.decision.config import DecisionRunConfig
    from dew.registry import to_record

    release = with_a_tokenizer(HF / fixture, tmp_path / "release")
    rows = Memory([{"example": example} for example in examples()]).read("memory").pipe(decisions).batch(8)
    config = DecisionRunConfig.cli(["--pretrained", str(release), "--rows.segments",
                                    json.dumps(to_record(SEGMENTS, tuple[Segment, ...])),
                                    "head:letters", "--head.count", "4",
                                    "--head.labels.names", *(LABELS.names or ()), "--head.labels.variants",
                                    *LABELS.variants, "--head.labels.cue", LABELS.cue, "--trainer.name",
                                    "shared", "--trainer.checkpoint-dir", str(tmp_path / "runs"),
                                    "--trainer.steps", "2", "--trainer.checkpoint-every", "None",
                                    "--trainer.eval-every", "None", "--trainer.log-every", "1",
                                    "--trainer.multi-host", "False", "--trainer.compilation-cache-dir",
                                    "None", "context:cross-context", "--context.layers", "0",
                                    "--context.form", "shared"],
                                   default=stated(DecisionRunConfig(data=rows),
                                                  model_fields={"dtype": "float32"}))
    state = config.run()
    gates = [np.asarray(leaf) for path, leaf in flat_tree(jax.device_get(state.variables["params"])).items()
             if "alpha_cross_attn" in path]
    assert gates and all(np.isfinite(gate).all() and np.any(gate != 0) for gate in gates)
