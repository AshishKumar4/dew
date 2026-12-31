"""Gated cross-attention (`dew.nn.cross_attention`) on par with IDEFICS's layer in transformers 5.16.1.

The block is checked against `IdeficsGatedCrossAttentionLayer` (modeling_idefics.py:678-803), run
live in float32 and, as the truth, in float64 with its float32 pins widened (check 1,
tests/reference_error.py): its output, and the gradients into the residual, the context and every
parameter, the gates drawn away from zero. What zero gates and an empty context leave of the
residual is exact. The decoder carries the blocks through its forward, its decode cache and its
scanned stack, each on par with the plain forward from float64, and in every form of residual it
carries. A loaded bundle trains the blocks beside a LoRA adapter's factors with the source frozen,
and its run's checkpoint restores them.
"""

import contextlib
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
from flax import linen as nn
from map_judge import marked_seeds
from model_support import TINY_DECODER, Digits, assert_forwards_alike, attending, decoder, flat_tree
from reference_error import as_given, assert_as_exact, assert_rows_near, torch_with_gradients, with_gradients
from serving_support import Served, assert_served_as_exact

from dew.batch import FROZEN, thaw
from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.inference import RunProcessor, TextGeneration
from dew.inference.serving_caches import PagedKV
from dew.interop.pretrained import Pretrained
from dew.layout import coordinates
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import decoder_norm
from dew.nn.cross_attention import CrossAttention, GatedCrossAttention, SharedCrossAttention, crossing
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, CONTEXT_SEGMENTS, CrossContext, ModelInputs
from dew.nn.mlp import GatedMLP
from dew.objectives.lm import LMObjective
from dew.sampling import Sampling
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

ROOT = Path(__file__).resolve().parents[1]
LLAMA = ROOT / "tests" / "fixtures" / "hf" / "llama-tiny"

B, S, D, H, C, FEATURES, WIDTH, EPS = 4, 5, 32, 4, 7, 48, 40, 1e-6
BLOCK = GatedCrossAttention(
    norm=decoder_norm("rms", epsilon=EPS, bias=False, scale_offset=False, scale_after_cast=True, dtype=None),
    feedforward=functools.partial(GatedMLP, hidden_features=WIDTH, out_features=D),
    emb_features=D, context_features=FEATURES, context_length=C, heads=H, kv_heads=H, head_dim=D // H)

VOCAB, SEQ, PROMPT = 37, 10, 4
CROSS = CrossAttention(layer_ids=(0, 2), context_length=6, context_features=24)
MODEL = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "num_layers": 3, "num_kv_heads": 2,
                             "cross_attention": CROSS})
"""A tiny decoder whose layers 0 and 2 read a context (`CROSS`), which test_shared_cross_attention.py builds
its shared contexts on."""


SEEDS = {"block float32": 512, "block bfloat16": 512, "base": 16, "decode": 16, "scan": 16, "fresh altup": 16,
         "fresh mhc": 32, "fresh single-pass-mhc": 16, "fresh depth": 16, "fresh ngpt": 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` on armada."""


@functools.cache
def block_shapes():
    """The block's parameters' shapes, traced once for every draw."""
    return nn.unbox(jax.eval_shape(BLOCK.init, jax.random.key(0), jnp.zeros((B, S, D)),
                          CrossContext(jnp.zeros((B, C, FEATURES)), jnp.ones((B,), jnp.int32))))["params"]


def block_draw(seed, dtype=np.float32):
    """The residual, a context, each row's real context tokens (one or more), the block's parameters
    with its gates away from zero, and a cotangent on its output, drawn from `seed` in `dtype`."""
    rng = np.random.default_rng(seed)
    shapes = block_shapes()

    def leaf(path, shape):
        name = path[-1].key
        if name == "kernel":
            return rng.standard_normal(shape.shape) / np.sqrt(shape.shape[0])
        if name == "scale":
            return 1 + 0.2 * rng.standard_normal(shape.shape)
        return rng.uniform(-1, 1, shape.shape)  # a gate, tanh's argument

    params = jax.tree_util.tree_map_with_path(leaf, shapes)
    drawn = (rng.standard_normal((B, S, D)), rng.standard_normal((B, C, FEATURES)), params,
             rng.standard_normal((B, S, D)))
    x, context, params, cotangent = jax.tree.map(lambda value: np.asarray(value, dtype), drawn)
    return x, context, params, rng.integers(1, C + 1, B).astype(np.int32), cotangent


@jax.jit
def dew_block(x, context, params, lengths, cotangent):
    """The block's output and its gradients into the residual, the context and the parameters."""
    def block(x, context, params):
        return BLOCK.apply({"params": params}, x, CrossContext(context, lengths))
    return with_gradients(block)(x, context, params, cotangent)


def idefics_block(wide: bool):
    """`IdeficsGatedCrossAttentionLayer` over Dew's parameters, transposed to torch's layout inside the
    arm so their gradients come back in Dew's, in float32 or, where `wide`, in float64: a row's context
    past its length is masked by the dtype's minimum, as IDEFICS's image attention mask is."""
    from transformers.models.idefics.configuration_idefics import IdeficsConfig
    from transformers.models.idefics.modeling_idefics import IdeficsGatedCrossAttentionLayer

    from _dew_torch.precision import float64

    @functools.cache
    def built(dtype):
        """The layer in `dtype`, built once under the arm's precision: every parameter it computes with is
        the draw's (`functional_call`), so one build serves every draw."""
        with float64() if wide else contextlib.nullcontext():
            config = IdeficsConfig(hidden_size=D, num_attention_heads=H, intermediate_size=WIDTH,
                                   rms_norm_eps=EPS, hidden_act="silu", vision_config={"embed_dim": FEATURES},
                                   attn_implementation="eager")
            return IdeficsGatedCrossAttentionLayer(config).to(dtype)

    def forward(x, context, params, *, lengths):
        layer = built(x.dtype)
        with float64() if wide else contextlib.nullcontext():
            mlp = params["mlp"]
            weights = {
                "input_layernorm.weight": params["input_layernorm"]["scale"],
                "post_attention_layernorm.weight": params["post_attention_layernorm"]["scale"],
                **{f"cross_attn.{name}.weight": params[name]["kernel"].T
                   for name in ("q_proj", "k_proj", "v_proj", "o_proj")},
                **{f"mlp.{name}.weight": mlp[name]["kernel"].T
                   for name in ("gate_proj", "up_proj", "down_proj")},
                "alpha_cross_attn": params["alpha_cross_attn"], "alpha_dense": params["alpha_dense"]}
            visible = torch.arange(C)[None, :] < torch.as_tensor(lengths)[:, None]
            mask = torch.where(visible, 0.0, torch.finfo(x.dtype).min).to(x.dtype)[:, None, None, :]
            return torch.func.functional_call(layer, weights, (x,), {
                "image_hidden_states": context, "image_attention_mask": mask,
                "cross_attention_gate": torch.ones(x.shape[:2], dtype=x.dtype)})

    @as_given
    def run(x, context, params, lengths, cotangent):
        arm = torch_with_gradients(functools.partial(forward, lengths=lengths))
        return arm(x, context, params, cotangent)
    return run


@pytest.mark.mesh(devices=4)
def test_a_blocks_documents_split_unlike_its_contexts_find_each_tokens_context_on_its_own_rows():
    """Row 21521: the block over a packed context whose call's documents (`CrossContext.queries`) an Explicit
    data axis splits by row and whose context's documents (`segments`) an Explicit tensor axis splits by row,
    a document of the call's with no context tokens beside two with: where each token joins its context's
    read (`documents.holds_keys`, the documents' spans at one placement of both sides) is the call's off
    any mesh, and the block's output too, within its products' rounding."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.documents import CrossDocuments, holds_keys

    x, context, params, _, _ = block_draw(21521)
    lengths = jnp.full((B,), 4, jnp.int32)
    queries = jnp.asarray([[1, 3, 2, 2, 0]] * B, jnp.int32)
    segments = jnp.asarray([[1, 1, 2, 2, 0, 0, 0]] * B, jnp.int32)

    def apply(queries, segments):
        out = BLOCK.apply({"params": params}, x, CrossContext(context, lengths, segments, queries))
        return out, holds_keys(CrossDocuments(queries, segments))

    alone = apply(queries, segments)
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), (AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        found = jax.jit(apply)(jax.device_put(queries, NamedSharding(mesh, PartitionSpec("data"))),
                               jax.device_put(segments, NamedSharding(mesh, PartitionSpec("tensor"))))
    # Where each token joins exactly; the block's products, partitioned otherwise, within their rounding.
    np.testing.assert_array_equal(np.asarray(found[1]), np.asarray(alone[1]))
    assert_rows_near(found[0], alone[0], "the block on a mesh", scaled=D * float(np.finfo(np.float32).eps))


@attending("reference")
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_the_block_computes_and_differentiates_as_idefics(precision):
    """Through both gated branches, the output and the gradients into the residual, the context and
    every parameter on par with IDEFICS's in float32 and in bfloat16 (check 1), over contexts of
    every length; the gates' products are at least float32."""
    dtype = {"float32": np.float32, "bfloat16": jnp.bfloat16}[precision]
    label = f"block {np.dtype(dtype).name}"
    assert_as_exact(dew_block, idefics_block(wide=False), functools.partial(block_draw, dtype=dtype), label,
                    seeds=SEEDS[label], truth_fn=idefics_block(wide=True))


def model_draw(model: CausalTransformer, *, gated: bool = True):
    """Check 1's draw for `model`: a seed's variables, their gates drawn away from zero where
    `gated`, and its tokens, a context and each row's context tokens, a row of none among them."""
    init = jax.jit(lambda *args: nn.unbox(model.init(*args)))

    cross = model.cross_attention
    assert cross is not None

    def draw(seed):
        rng = np.random.default_rng(seed)
        ids = rng.integers(0, VOCAB, (B, SEQ)).astype(np.int32)
        context = rng.standard_normal((B, cross.context_length, model.context_width)).astype(np.float32)
        lengths = rng.integers(0, cross.context_length + 1, B).astype(np.int32)
        lengths[0] = 0
        variables = init(jax.random.key(seed), ids)
        if gated:
            variables = jax.tree_util.tree_map_with_path(
                lambda path, leaf: (rng.uniform(-1, 1, leaf.shape).astype(np.float32)
                                    if path[-1].key.startswith("alpha_") else leaf), variables)
        return variables, ids, context, lengths
    return draw


def logits(model):
    """`model`'s logits over a draw's tokens reading its context, compiled."""
    @jax.jit
    def run(variables, ids, context, lengths):
        return model.apply(variables, ids, conditioning={CONTEXT: context, CONTEXT_LENGTHS: lengths})
    return run


def float64(model):
    """`model` in float64 on the reference kernel, which keeps float64 where a fused one narrows."""
    return model.clone(dtype=jnp.float64)


def _without_blocks(variables):
    """`variables` with every cross-attention block's leaves left out."""
    def kept(tree, path=()):
        if not isinstance(tree, dict):
            return tree
        return {name: kept(child, (*path, name)) for name, child in tree.items()
                if not crossing((*path, name))}
    return kept(dict(variables))


def decoded(model: CausalTransformer):
    """`model`'s prompt prefilled with its context into a fresh cache, then each later token a step
    with none: the logits from the prompt's last position on, compiled."""
    @jax.jit
    def run(variables, ids, context, lengths):
        _, made = model.apply(variables, ids.shape[0], method=CausalTransformer.init_cache, mutable=["cache"])
        out, held = model.apply({**variables, **made}, ids[:, :PROMPT], decode=True, mutable=["cache"],
                                conditioning={CONTEXT: context, CONTEXT_LENGTHS: lengths})
        steps = [out[:, -1]]
        for position in range(PROMPT, SEQ):
            out, held = model.apply({**variables, **held}, ids[:, position:position + 1], decode=True,
                                    mutable=["cache"])
            steps.append(out[:, -1])
        return jnp.stack(steps, axis=1)
    return run


@pytest.fixture(scope="module")
@attending("reference")
def source():
    return Pretrained.load(LLAMA, dtype="float32")


@attending("reference")
def test_a_bundle_of_a_cross_attending_model_is_its_sources_carrying_it(source):
    """A bundle of a model that reads a context through cross-attention (`PretrainedDecoder.carrying`,
    which a run's load and a decision's release both build it through) is its source's, laid out as the
    model without its blocks, carrying the model: its config is the source's, its model the attached one,
    and its export, which no family's format holds, is refused (ledger 4799); `from_model`, which writes
    the layout the model's own family states, refuses the model at once."""
    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.pretrained import PretrainedDecoder

    attached = source.with_cross_attention(CrossAttention(layer_ids=(1,), context_length=3,
                                                          context_features=8), key=0)
    bundle = PretrainedDecoder.carrying(attached.model, attached.variables)
    assert bundle.model == attached.model
    assert bundle.config == PretrainedDecoder.from_model(source.model, source.variables).config
    with pytest.raises(ValueError):
        bundle.export()
    with pytest.raises(ExportRefused):
        PretrainedDecoder.from_model(attached.model, attached.variables)


@attending("reference")
def test_the_blocks_train_beside_an_adapter_with_the_source_frozen(source, tmp_path):
    """Attached to a loaded source, the blocks train and the source stays frozen; attached beside a
    LoRA adapter in either order, the blocks and the factors train together. An objective over the
    bundle reads the batch's context and moves the gates off zero, every frozen leaf as it was, and
    the run's checkpoint restores the model with its blocks; the source's own format holds no
    blocks, so the bundle refuses to export to it."""
    cross = CrossAttention(layer_ids=(1,), context_length=3, context_features=8)
    attached = source.with_cross_attention(cross, key=0)
    assert all(crossing(path) for path in flat_tree(attached.variables["params"]))
    assert FROZEN in attached.variables
    lora = LoRA(rank=2, modules=("q_proj",))
    before, after = attached.adapt(lora, key=1), source.adapt(lora, key=1).with_cross_attention(cross, key=0)
    assert set(flat_tree(before.variables["params"])) == set(flat_tree(after.variables["params"]))
    assert any("lora_A" in path for path in flat_tree(before.variables["params"]))
    with pytest.raises(ValueError):
        attached.export()
    with pytest.raises(ValueError):
        attached.with_cross_attention(cross, key=0)

    rng = np.random.default_rng(0)
    rows = 2 * jax.device_count()
    inputs = ModelInputs(jnp.asarray(rng.integers(0, 256, (rows, 8)), jnp.int32), conditioning={
        CONTEXT: jnp.asarray(rng.standard_normal((rows, 3, 8)), jnp.float32),
        CONTEXT_LENGTHS: jnp.asarray(rng.integers(1, 4, rows), jnp.int32)})
    checkpoints = Checkpoints(str(tmp_path / "run"))
    trainer = Trainer(LMObjective(before, 7), optax.sgd(0.1), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)), checkpoints=checkpoints)
    initial = trainer.initial_state()
    state = trainer.fit(Loader(train=lambda partition: iter([{"text": inputs}] * 2), val=None, records=rows,
                               batch=rows), steps=2, log_every=2, checkpoint_every=2)
    checkpoints.wait()
    for before_leaf, after_leaf in zip(jax.tree.leaves(initial.variables[FROZEN]),
                                       jax.tree.leaves(state.variables[FROZEN]), strict=True):
        np.testing.assert_array_equal(np.asarray(before_leaf), np.asarray(after_leaf))
    gates = {path: np.asarray(leaf) for path, leaf in flat_tree(thaw(state.variables)["params"]).items()
             if "alpha_" in path}
    assert gates and all(np.all(gate != 0) for gate in gates.values())
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(state.variables["params"]))
    restored = Pretrained.from_run(tmp_path / "run")
    assert restored.model.cross_attention == cross
    kept = flat_tree(thaw(restored.variables))
    for path, leaf in flat_tree(thaw(state.variables)).items():
        np.testing.assert_array_equal(np.asarray(kept[path]), np.asarray(leaf), err_msg=path)


BESIDE_SOURCE_SEEDS = 8
"""Blocks attached beside a whole source, their gates zero, against the source: one function in two
programs, whose errors from float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@attending("reference")
def test_the_blocks_train_beside_a_whole_source_where_it_is_not_frozen(source):
    """With `frozen=False` the blocks join an unsplit source's weights, which all train beside them, a
    full fine-tune: the source's leaves are its own, the blocks' gates zero, so the bundle computes
    what the source does, and two steps move the source's weights and the gates both. A LoRA adapter
    over it, attached in either order, trains its factors and the blocks over the frozen base."""
    cross = CrossAttention(layer_ids=(1,), context_length=3, context_features=8)
    attached = source.with_cross_attention(cross, key=0, frozen=False)
    assert FROZEN not in attached.variables
    held, own = flat_tree(attached.variables["params"]), flat_tree(thaw(source.variables)["params"])
    assert {path for path in held if not crossing(path)} == set(own)
    for path, leaf in own.items():
        np.testing.assert_array_equal(np.asarray(held[path]), np.asarray(leaf), err_msg=path)

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (1, 8), 0, 256),)

    assert_forwards_alike(lambda tokens: attached.model.apply(attached.variables, tokens),
                          (source.model, source.variables), draw, "blocks beside a whole source",
                          seeds=BESIDE_SOURCE_SEEDS)
    lora = LoRA(rank=2, modules=("q_proj",))
    later = attached.adapt(lora, key=1)
    earlier = source.adapt(lora, key=1).with_cross_attention(cross, key=0, frozen=False)
    for adapted in (later, earlier):
        held = flat_tree(adapted.variables["params"])
        assert any("alpha_" in path for path in held) and any("lora_A" in path for path in held)
        assert all(crossing(path) or "lora_" in path for path in held)
    assert set(flat_tree(later.variables["params"])) == set(flat_tree(earlier.variables["params"]))

    rng = np.random.default_rng(0)
    rows = 2 * jax.device_count()
    inputs = ModelInputs(jnp.asarray(rng.integers(0, 256, (rows, 8)), jnp.int32), conditioning={
        CONTEXT: jnp.asarray(rng.standard_normal((rows, 3, 8)), jnp.float32),
        CONTEXT_LENGTHS: jnp.asarray(rng.integers(1, 4, rows), jnp.int32)})
    trainer = Trainer(LMObjective(attached, 7), optax.sgd(0.1), key=jax.random.key(3), mesh=MeshSpec(),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    initial = flat_tree(thaw(trainer.initial_state().variables)["params"])
    state = trainer.fit(Loader(train=lambda partition: iter([{"text": inputs}] * 2), val=None, records=rows,
                               batch=rows), steps=2, log_every=2)
    trained = flat_tree(thaw(state.variables)["params"])
    assert FROZEN not in state.variables
    moved = {path for path, leaf in trained.items() if not np.array_equal(np.asarray(leaf), initial[path])}
    assert any(not crossing(path) for path in moved) and any("alpha_" in path for path in moved)


SERVED = CrossAttention(layer_ids=(0,), context_length=4, context_features=6)
PROMPTS = [[1, 2], [5], [1, 2, 3, 4, 5, 6, 7], [9, 8], [3, 2, 1]]
CONTEXT_TOKENS = [2, 4, 3, 0, 1]
"""Each request's context tokens; the fourth request carries none."""


@functools.cache
def served_task(eos_token_ids: int | None = 12) -> TextGeneration:
    """model_support's one-layer decoder with a block before its layer, its gates drawn away from
    zero, as a greedy task stopping at `eos_token_ids`, at its budget alone where None."""
    model = decoder().clone(max_seq_len=128, cross_attention=SERVED)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.full_like(leaf, 0.8) if path[-1].key.startswith("alpha_") else leaf, params)
    return TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=eos_token_ids))


def drawn_context(index: int, row: np.ndarray) -> dict[str, np.ndarray]:
    """Request `index`'s context in the draw of `row`: as many tokens as its own (`CONTEXT_TOKENS`), drawn
    from the row."""
    context = np.random.default_rng([*row.tolist(), index]).standard_normal((1, SERVED.context_length, 6))
    return {CONTEXT: context.astype(np.float32),
            CONTEXT_LENGTHS: np.asarray([CONTEXT_TOKENS[index]], np.int32)}


def request(index: int, length: int | None = None) -> ModelInputs:
    """Request `index`'s prompt with a context of `length` tokens (its own count where None), drawn
    from the request's index."""
    length = CONTEXT_TOKENS[index] if length is None else length
    context = np.random.default_rng([11, index, length]).standard_normal((1, SERVED.context_length, 6))
    return ModelInputs(jnp.asarray([PROMPTS[index]], jnp.int32), conditioning={
        CONTEXT: jnp.asarray(context, jnp.float32), CONTEXT_LENGTHS: jnp.asarray([length], jnp.int32)})


@attending("reference")
@pytest.mark.parametrize("options", [
    pytest.param({}, id="dense", marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param({"cache": PagedKV(page_size=4, pages=40)}, id="paged",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param({"cache": PagedKV(page_size=4, pages=40), "chunk": 3}, id="chunked",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param({"cache": PagedKV(page_size=4, pages=40, prefix_cache=True), "chunk": 3}, id="prefix",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128))])
def test_served_requests_score_their_draws_from_their_own_contexts(options, request):
    """Requests of their own contexts, one with none, served together over a dense cache, a pool of pages,
    pieces
    of three tokens and a prefix cache, greedily to their budgets, then a repeat of one and the same prompt
    under another context in rounds of their own: each draws what it draws alone, and scores each drawn
    token on par with a full forward over its prompt, its context and the tokens drawn before it (check 1,
    over its mark's seeds, sized paired by `seeds_for`), truth float64's. Each cell's draws run in map tasks
    of 128 to stay within the per-task time budget (row 7231)."""
    requests = [Served(len(prompt), conditioning=functools.partial(drawn_context, index))
                for index, prompt in enumerate(PROMPTS)]
    # A repeat of the third request in a round of its own, its prefix pages shared under its context, and
    # the same prompt reading one token of it in the next, whose pages it shares none of: each scored from
    # its own context, so a restored prefix that moved a likelihood and kept the greedy tokens fails.
    repeated = [Served(len(PROMPTS[2]), conditioning=functools.partial(drawn_context, 2)),
                Served(len(PROMPTS[2]), conditioning=lambda row: {
                    **drawn_context(2, row), CONTEXT_LENGTHS: np.asarray([1], np.int32)})]
    site = ", ".join(options) or "dense"
    assert_served_as_exact(served_task(eos_token_ids=None), [*requests, *repeated], f"served contexts {site}",
                           serving={"slots": 4, "capacity": 128, "admission": 2, **options},
                           rounds=(len(requests), 1, 1), seeds=(marked_seeds(request),) * 2)


def test_a_servers_room_counts_the_contexts_an_admission_brings():
    """An admission's contexts reach the device after its room is read, so each row's counts with what the
    step places and not with what the device holds already, whatever its request carries."""
    from dew.inference.serving import Server
    from dew.inference.serving_kernel import AdmittedSize, Piece

    cross = CrossAttention(layer_ids=(0,), context_length=512, context_features=64)
    model = decoder().clone(max_seq_len=128, cross_attention=cross)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    server = Server.from_task(TextGeneration(model, params, sampling=Sampling(temperature=0)), slots=2,
                              capacity=128)
    assert server.cross is not None
    _, features, dtype = server.cross
    (one,), (two,) = (server.programs.terms(AdmittedSize(rows, Piece(64))) for rows in (1, 2))
    assert two[1] - one[1] >= cross.context_length * features * np.dtype(dtype).itemsize


@pytest.mark.parametrize("cross", [CROSS, SharedCrossAttention(layer_ids=(0, 2), context_length=6)],
                         ids=["own attention", "the layer's attention"])
def test_a_cached_document_reads_its_own_context_without_it(cross):
    """A packed row's prefill, documents 1 and 2 two tokens each over a context of two tokens, one each
    (`CONTEXT_SEGMENTS` [1, 2]), into a cache, then calls without the context: a step continuing document
    2, a call continuing it and starting document 3, and a step continuing document 3. Document 2's later
    tokens read its own context alone and document 3's none, in every call: their logits are the same, bit
    for bit, whatever document 1's tokens and its context token (and, for document 3, document 2's), as
    the cache keeps each context token's document and the row's last document beside the keys and values
    and moves the last on with each call, for both blocks. The kept keys alone, every later call read both
    documents' context. A row whose context names no documents is read whole by every later token."""
    model = MODEL.clone(cross_attention=cross)
    variables, ids, context, _ = model_draw(model)(1)
    packed = coordinates(segments=jnp.asarray([[1, 1, 2, 2]] * B, jnp.int32),
                         positions=jnp.asarray([[0, 1, 0, 1]] * B, jnp.int32), max_segments=2)
    later = [(slice(4, 5), [1], [2]), (slice(5, 7), [1, 2], [3, 0]), (slice(7, 8), [1], [1])]
    _, made = model.apply(variables, B, method=CausalTransformer.init_cache, mutable=["cache"])

    def decoded(ids, context, *, named: bool) -> np.ndarray:
        given = {CONTEXT: context[:, :2], CONTEXT_LENGTHS: jnp.full((B,), 2, jnp.int32)}
        given |= {CONTEXT_SEGMENTS: jnp.asarray([[1, 2]] * B, jnp.int32)} if named else {}
        _, held = model.apply({**variables, **made}, ids[:, :4], decode=True, mutable=["cache"],
                              coordinates=packed, conditioning=given)
        found = []
        for tokens, documents, positions in later:
            on = coordinates(segments=jnp.asarray([documents] * B, jnp.int32),
                             positions=jnp.asarray([positions] * B, jnp.int32), max_segments=2)
            out, held = model.apply({**variables, **held}, ids[:, tokens], decode=True, mutable=["cache"],
                                    coordinates=on)
            found.append(np.asarray(out))
        return np.concatenate(found, axis=1)

    first = ids.copy()
    first[:, :2] = (ids[:, :2] + 1) % VOCAB
    second = context.copy()
    second[:, 0] = -context[:, 0]
    both = second.copy()
    both[:, 1] = -context[:, 1]
    found = decoded(ids, context, named=True)
    np.testing.assert_array_equal(found, decoded(first, second, named=True))
    # Document 3's tokens, the call's second and the last step, read no context.
    np.testing.assert_array_equal(found[:, 2:], decoded(ids, both, named=True)[:, 2:])
    assert not np.array_equal(decoded(ids, context, named=False), decoded(ids, second, named=False))
