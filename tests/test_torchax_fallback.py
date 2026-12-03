"""Tier 3: transformers' own forward, run by torchax: `Pretrained.load` of an unregistered causal LM
no registered convention computes, and `Pretrained.load(..., fallback="torchax")` of any.

The offline cases build a tiny random GPT-NeoX, an architecture Dew has no
family for and whose rotary `inv_freq` is a buffer, save it the way
transformers saves any checkpoint, and load it back through the fallback.
The network case runs the released GPT-2, pinned to a commit.

Bounds. The fp32 forward is transformers' own op sequence run by torchax as
XLA ops, so only summation order separates the two. On the tiny model over
its fixed rows the logits differ by at most 2.8e-7 (magnitude 0.67), and
`LOGITS` is about twice that. The objective's loss (5.561) scores the
captured head input through `chunked_cross_entropy`'s own logsumexp and
lands one fp32 ulp (4.8e-7) from torch's; `LOSS` is two.
"""

import contextlib
import copy
import dataclasses
import functools
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
import transformers
from interop_support import token_draw
from jax.sharding import PartitionSpec as P
from model_support import attending
from reference_error import (
    as_given,
    assert_as_exact,
    dew_path,
    equations,
    torch_with_gradients,
    widened,
    with_gradients,
)

from _dew_torch.precision import float64, float64_twin
from dew.batch import coordinates
from dew.data.dataset import Loader
from dew.distributed.placement import Layout
from dew.interop import Pretrained
from dew.interop.pretrained import PretrainedFallback
from dew.interop.torchax_fallback import TorchCausalLM, TorchLayout, TransformersTierWarning
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.protocols import Lacks
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer, TrainerAdvanced

# CI runs this file in tasks of its own: torchax renames torch's privateuse1 backend process-wide.
pytestmark = pytest.mark.torchax

SEQ = 16
ROWS = 8
TINY = {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
        "intermediate_size": 256, "vocab_size": 256, "max_position_embeddings": 64}
LOGITS = 6e-7
LOSS = 1e-6
GRADIENT = 1.7e-6
"""Twice the worst leaf's max |Δgrad| over its max |grad| measured on CPU,
8.3e-7 at the first layer's post-attention norm bias."""
HEAD_SEEDS, BF16_SEEDS = 512, 512
"""Each site's check-1 seeds, sized by `seeds_for` on armada: the most any of its cases took (the
softcap head's and GPT-NeoX's)."""


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """A random GPT-NeoX checkpoint on disk, and the torch model that wrote it."""
    torch.manual_seed(0)
    model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY)).eval()
    directory = tmp_path_factory.mktemp("neox")
    model.save_pretrained(directory)
    return directory, model


@pytest.fixture(scope="module")
def loaded(source):
    with pytest.warns(UserWarning):
        return Pretrained.load(source[0], fallback="torchax", dtype="float32")


@pytest.fixture(scope="module")
def tokens():
    return np.random.RandomState(0).randint(0, TINY["vocab_size"], (ROWS, SEQ + 1)).astype(np.int32)


def torch_logits(model, ids) -> np.ndarray:
    """`model`'s logits over `ids` at their own width in float64 numpy: a float32 model's exactly, a
    float64 twin's unrounded."""
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(ids, np.int64))).logits.double().numpy()


def objective_loss(objective, variables, tokens, *, scalar: bool = False):
    stats, _ = objective.loss(variables, {"text": tokens},
                              Step(step=jnp.int32(0), key=jax.random.key(1), ema=None))
    loss = objective.reduce_loss(stats)[0]
    return loss if scalar else float(loss)



def token_draws(tokens):
    """Check 1's draw of token rows: `tokens` (the fixture's) at seed 0, else rows of their shape
    drawn uniformly from the vocabulary; and the loss's cotangent, one, a step's."""
    def draw(seed):
        if seed == 0:
            return tokens, np.float32(1)
        rows = np.random.default_rng(seed).integers(0, TINY["vocab_size"], tokens.shape).astype(np.int32)
        return rows, np.float32(1)

    return draw


def loss_and_gradients(loaded, model, params):
    """A draw's LM loss of the fallback-loaded model and its gradient for each parameter `model`
    (its torch twin) names under the draw's cotangent (`with_gradients`), the loss as `[1]`: the
    function check 1 holds against torch's step."""
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)

    @jax.jit
    def step(params, ids, cotangent):
        return with_gradients(lambda params: objective_loss(
            objective, {**loaded.variables, "params": params}, ids, scalar=True))(params, cotangent)

    names = [name for name, _ in model.named_parameters()]

    def dew_fn(ids, cotangent):
        value, grads = step(params, ids, cotangent)
        return {"loss": value[None]} | {name: grads[name] for name in names}

    return dew_fn

def test_a_load_reads_each_tensor_by_name_from_its_checkpoint(source, loaded, tmp_path):
    """A tier-3 load reads its checkpoint's tensors by name, memory-mapped, into a model built on the
    meta device (ledger 1493): every parameter is the source's own, bit for bit, and a parameter the
    checkpoint lacks is refused, named, where a draw would stand in for the source's."""
    from safetensors.numpy import load_file, save_file

    directory, model = source
    params = loaded.variables["params"]
    held = {name: value for name, value in model.state_dict().items() if name in params}
    assert set(held) == set(params)
    for name, value in held.items():
        np.testing.assert_array_equal(np.asarray(params[name]), value.numpy(), err_msg=name, strict=True)
    lacking = tmp_path / "lacking"
    shutil.copytree(directory, lacking)
    tensors = load_file(lacking / "model.safetensors")
    del tensors["gpt_neox.layers.0.mlp.dense_h_to_4h.weight"]
    save_file(tensors, lacking / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError):
        Pretrained.load(lacking, fallback="torchax", dtype="float32")


def test_the_transformers_forward_refuses_packed_experts(source):
    """`packed_weights` serves the expert banks of a decoder Dew translates; the transformers forward
    loads its weights dense, so a load asking for both is refused, not loaded dense silently."""
    with pytest.raises(ValueError):
        Pretrained.load(source[0], fallback="torchax", dtype="float32", packed_weights=True)


def test_a_checkpoint_transformers_converts_is_refused_where_it_lacks_a_parameter(tmp_path):
    """A tier-3 checkpoint in a layout transformers' load converts (OLMoE's experts a tensor each, which it
    fuses) loads through that load, and is refused where it lacks a parameter its model's class names,
    which that load would draw, as a checkpoint read by name is (ledger 1493)."""
    from safetensors.numpy import load_file, save_file

    config = transformers.OlmoeConfig(vocab_size=256, hidden_size=32, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                      num_experts=2, num_experts_per_tok=1, max_position_embeddings=64)
    transformers.OlmoeForCausalLM(config).eval().save_pretrained(tmp_path)
    tensors = load_file(tmp_path / "model.safetensors")
    assert any(".mlp.experts.0." in name for name in tensors)
    with pytest.warns(TransformersTierWarning):
        Pretrained.load(tmp_path, fallback="torchax", dtype="float32")
    del tensors["model.layers.0.self_attn.q_proj.weight"]
    save_file(tensors, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError):
        Pretrained.load(tmp_path, fallback="torchax", dtype="float32")


def test_two_tier_3_models_place_their_names_side_by_side(loaded, tmp_path):
    """A run of two tier-3 models (a distillation's student and teacher) places each one's torch names by
    its own plan, the second refining the layout the first refined (`TorchCausalLM.placement`), and one
    name two models would place differently is refused, which one layout cannot place both by."""
    ctrl = transformers.CTRLConfig(n_positions=32, n_embd=64, n_layer=2, n_head=4, dff=128, vocab_size=256)
    transformers.CTRLLMHeadModel(ctrl).eval().save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        other = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    both = other.model.placement(loaded.model.placement(Layout()))
    assert isinstance(both, TorchLayout)
    assert both.axes("gpt_neox.layers.0.attention.query_key_value.weight", 2) == ("mlp", "embed")
    assert both.axes("transformer.w.weight", 2) == ("vocab", "embed")
    assert loaded.model.placement(both) == both
    with pytest.raises(ValueError):
        loaded.model.placement(TorchLayout(names=(("gpt_neox.embed_in.weight", ("embed", "vocab")),)))


def test_the_logits_and_the_objective_loss_are_transformers(source, loaded, tokens):
    """`apply` is the torch forward, and LMObjective's chunked loss over the
    captured head input and the head weight is transformers' own loss."""
    _, model = source
    logits = np.asarray(loaded.model.apply(loaded.variables, jnp.asarray(tokens)))
    assert np.abs(logits - torch_logits(model, tokens)).max() <= LOGITS
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)
    ids = torch.from_numpy(tokens.astype(np.int64))
    with torch.no_grad():
        expected = float(model(ids, labels=ids).loss)
    assert abs(objective_loss(objective, loaded.variables, tokens) - expected) <= LOSS


def test_the_gradients_are_transformers(source, loaded, tokens):
    """jax.grad of LMObjective's loss is torch autograd of transformers' own
    loss, leaf for leaf, so every path to the head and the embedding trains."""
    _, model = source
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)
    ids = torch.from_numpy(tokens.astype(np.int64))
    model.zero_grad()
    model(ids, labels=ids).loss.backward()
    grads = jax.grad(lambda params: objective_loss(objective, {**loaded.variables, "params": params}, tokens,
                                                   scalar=True))(
        {name: jnp.asarray(leaf) for name, leaf in loaded.variables["params"].items()})
    for name, parameter in model.named_parameters():
        expected = parameter.grad.numpy()
        assert np.abs(np.asarray(grads[name]) - expected).max() <= GRADIENT * np.abs(expected).max(), name


@attending("reference")
def test_a_recomputed_step_is_as_exact_as_transformers_and_keeps_less(source, loaded, tokens):
    """With `remat`, a step's backward recomputes each of the source's decoder layers from its inputs, and
    holds less: its compiled step's temporaries below the unrecomputed step's. Its LM loss and every
    parameter's gradient are as exact as transformers' own step over the same weights (check 1, torch's
    float64 twin the truth, row 13147). Its record names its rung, and the ladder climbs no further."""
    _, model = source
    recomputed = dataclasses.replace(loaded, model=loaded.model.clone(remat=True))
    assert loaded.model.recompute_more() == recomputed.model and recomputed.model.recompute_more() is None
    assert loaded.model.recompute_record() is None
    assert loaded.model.restore_recompute(recomputed.model.recompute_record()) == recomputed.model
    params = {name: jnp.asarray(leaf) for name, leaf in loaded.variables["params"].items()}

    def temporaries(held):
        objective = LMObjective(held, seq_len=SEQ, ema_decay=None)
        step = jax.jit(jax.grad(lambda params: objective_loss(
            objective, {**held.variables, "params": params}, tokens, scalar=True)))
        return step.lower(params).compile().memory_analysis().temp_size_in_bytes

    kept, recomputing = temporaries(loaded), temporaries(recomputed)
    assert recomputing < kept, (recomputing, kept)
    reference_model = copy.deepcopy(model)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def reference_fn(ids, cotangent):
        return torch_step(reference_model, ids, cotangent)

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.float64)

    assert_as_exact(loss_and_gradients(recomputed, model, params), reference_fn, token_draws(tokens),
                    "torchax recomputed LM step", seeds=8, truth_fn=truth_fn)


@pytest.mark.mesh
def test_trainer_steps_move_the_params_and_place_them_by_name(loaded, tokens):
    """AdamW through the Trainer on a fsdp x tensor mesh: the loss falls,
    every parameter moves, the rotary buffers come back bitwise, and the
    torch names take the specs the model's tensor-parallel plan gives them: a trainer built from Python
    takes the layout as the objective's model refines it (`Objective.placement`, ledger 2777)."""
    params, buffers = loaded.variables["params"], loaded.variables["buffers"]
    assert set(buffers) == {"gpt_neox.rotary_emb.inv_freq", "gpt_neox.rotary_emb.original_inv_freq"}
    assert not set(params) & set(buffers)
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)
    rows = math.lcm(ROWS, jax.device_count())
    batch = tokens[np.arange(rows) % ROWS]
    data = Loader(train=lambda partition: iter([{"text": batch}] * 4), val=None, records=rows, batch=rows)
    trainer = Trainer(objective, optax.adamw(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2, tensor=2), advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
    assert trainer.layout == objective.placement(Layout(min_shard=1)) != Layout(min_shard=1)

    state = trainer.fit(data, steps=4, log_every=1)

    assert objective_loss(objective, state.variables, batch) < objective_loss(
        objective, loaded.variables, batch)
    moved = state.variables["params"]
    assert all(bool(jnp.any(jnp.asarray(params[name]) != moved[name])) for name in params)
    for name, buffer in buffers.items():
        np.testing.assert_array_equal(np.asarray(state.variables["buffers"][name]), buffer)
    layer = "gpt_neox.layers.0"
    assert moved[f"{layer}.attention.query_key_value.weight"].sharding.spec == P("tensor", "fsdp")
    # The row-parallel projection, [embed, mlp] in torch: the residual width
    # takes fsdp and the 4h width the tensor axis (40e6435b's Megatron 2-D).
    assert moved[f"{layer}.mlp.dense_4h_to_h.weight"].sharding.spec == P("fsdp", "tensor")
    assert moved["gpt_neox.embed_in.weight"].sharding.spec == P(("fsdp", "tensor"))


@pytest.mark.mesh(devices=4)
def test_a_load_onto_a_mesh_places_the_torch_names_by_the_models_plan(source):
    """A tier-3 source loaded onto a mesh (a run's frozen source, `RunConfig.source_placement`) lies as its
    model's tensor-parallel plan places its torch names (`TorchCausalLM.placement`): a column-split
    projection's output width on the tensor axis and its input on fsdp, a row-split one's the other way,
    its token table's rows over both; a tensor the plan names nothing for, a norm's, by the shape."""
    with pytest.warns(UserWarning):
        placed = Pretrained.load(source[0], fallback="torchax", dtype="float32",
                                 mesh=MeshSpec(fsdp=2, tensor=2), layout=Layout(min_shard=1))
    assert isinstance(placed.model.placement(Layout()), TorchLayout)
    params, layer = placed.variables["params"], "gpt_neox.layers.0"
    assert params[f"{layer}.attention.query_key_value.weight"].sharding.spec == P("tensor", "fsdp")
    assert params[f"{layer}.attention.dense.weight"].sharding.spec == P("fsdp", "tensor")
    assert params[f"{layer}.mlp.dense_h_to_4h.weight"].sharding.spec == P("tensor", "fsdp")
    assert params["gpt_neox.embed_in.weight"].sharding.spec == P(("fsdp", "tensor"))


@pytest.mark.mesh(devices=4)
def test_a_frozen_torch_base_kept_whole_drops_fsdp_from_the_name_tables_placement(loaded, tokens):
    """`Layout.frozen_whole` reaches a torch-named tree: the model's tensor-parallel plan picks each
    tensor's axes (`TorchLayout`), and the one placement keeps the frozen tensors whole over fsdp, split
    over the tensor axis as the plan splits them, while the trained ones, their moments and one step's
    update lie as the split layout lays them."""
    from dew.batch import FROZEN, freeze
    from dew.distributed.batches import shard_batch
    from dew.mesh import mesh_axes

    variables = freeze(loaded.variables, lambda path: ".layers.1." in path[1])
    mesh = MeshSpec(fsdp=2, tensor=2)
    rows = math.lcm(ROWS, jax.device_count())
    batch = {"text": tokens[np.arange(rows) % ROWS]}

    def stepped(frozen_whole: bool):
        objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None, variables=variables)
        trainer = Trainer(objective, optax.adamw(1e-2), key=jax.random.key(0), mesh=mesh, checkpoints=None,
                          tracker=None,
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, frozen_whole=frozen_whole)))
        trainer.device_mesh = mesh.build(jax.devices()[:4])
        state, shardings, _ = trainer.place()
        placed = shard_batch(trainer.device_mesh, batch)
        trained, *_ = trainer.compile(state, placed)(state, placed)
        return shardings, jax.device_get(trained.variables["params"])

    def unsplit(entry):
        kept = [axis for axis in mesh_axes(entry) if axis != "fsdp"]
        return tuple(kept) if kept else None

    split, split_trained = stepped(frozen_whole=False)
    whole, whole_trained = stepped(frozen_whole=True)
    split_frozen = {name: sharding.spec for name, sharding in split.variables[FROZEN].items()}
    whole_frozen = {name: sharding.spec for name, sharding in whole.variables[FROZEN].items()}
    assert any("fsdp" in mesh_axes(entry) for spec in split_frozen.values() for entry in spec)
    assert whole_frozen == {name: P(*map(unsplit, spec)) for name, spec in split_frozen.items()}
    assert whole_frozen["gpt_neox.layers.0.attention.query_key_value.weight"] == P("tensor", None)
    for field in ("params", "opt_state"):
        tree = (lambda placement: placement.variables["params"]) if field == "params" else (
            lambda placement: placement.opt_state)
        assert [sharding.spec for sharding in jax.tree.leaves(tree(whole))] == [
            sharding.spec for sharding in jax.tree.leaves(tree(split))]
    for got, want in zip(jax.tree.leaves(whole_trained), jax.tree.leaves(split_trained), strict=True):
        np.testing.assert_array_equal(got, want)


GEMMA2 = {**TINY, "intermediate_size": 128, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 32,
          "final_logit_softcapping": 2.0, "query_pre_attn_scalar": 16}
LLAMA = {**TINY, "num_key_value_heads": 2, "tie_word_embeddings": True}
HEADS = {"zero bias": ("TorchCausalLM", "float32"), "bias": ("TorchCausalLM", "float32"),
         "softcap": ("TorchCausalLM", "float32"), "tied": ("TorchTableLM", "float32"),
         "bf16 tied": ("TorchTableLM", "bfloat16")}
"""Each head below, the module it loads as and the dtype its checkpoint stores.
Every one computes in float32; a bf16 checkpoint computing in bf16 is
`test_bf16_compute_gradients_are_as_exact_as_torchs_bf16`'s."""


def head_model(head):
    """A random causal LM: Phi's lm_head with its bias as initialized (zero)
    or drawn, Gemma 2's softcapped head, or Llama's head tied to its
    embedding, a plain product, stored in float32 or bf16."""
    torch.manual_seed(0)
    if head == "softcap":
        return transformers.Gemma2ForCausalLM(transformers.Gemma2Config(**GEMMA2)).eval()
    if head.endswith("tied"):
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA)).eval()
        return model.to(torch.bfloat16) if head.startswith("bf16") else model
    model = transformers.PhiForCausalLM(transformers.PhiConfig(**TINY)).eval()
    if head == "bias":
        with torch.no_grad():
            model.lm_head.bias.normal_(0, 0.5)
    return model


def torch_step(model, tokens, cotangent, stored=torch.float32) -> dict[str, np.ndarray]:
    """transformers' own loss over `tokens` and the gradient of every parameter under the draw's
    `cotangent` (`torch_with_gradients`), rounded to the `stored` dtype a parameter is kept in, as
    float64 arrays. Each parameter enters at float32 (float64 in a float64 model) and is cast to its
    own dtype inside, so a bf16 model's gradients are its own, exactly widened."""
    ids = torch.from_numpy(tokens.astype(np.int64))
    entry = torch.float64 if next(model.parameters()).dtype == torch.float64 else torch.float32
    own = {name: parameter.dtype for name, parameter in model.named_parameters()}
    weights = {name: parameter.detach().to(entry).numpy() for name, parameter in model.named_parameters()}

    def loss(params):
        typed = {name: value.to(own[name]) for name, value in params.items()}
        return torch.func.functional_call(model, typed, (ids,), {"labels": ids}).loss

    value, gradients = torch_with_gradients(loss)(weights, cotangent)
    return {"loss": np.asarray([value], np.float64)} | {
        name: torch.from_numpy(gradient).to(stored).double().numpy() for name, gradient in gradients.items()}


@pytest.mark.parametrize("head", HEADS)
def test_a_head_trains_as_transformers_does_by_what_it_is(head, tokens, tmp_path):
    """A head that adds anything to the product, even a bias that is zero
    now, loads as a model a loss scores whole; a plain head, tied or bf16,
    as one whose head input and weight it scores. Either way LMObjective's
    loss and its gradient of every parameter, the head bias included, are
    as exact as transformers' own over the same stored weights, both measured
    from transformers in float64 (tests/reference_error.py); a bf16 store's
    gradients round to bf16 on both sides, as the parameters they update are
    kept."""
    module, stored = HEADS[head]
    model = head_model(head)
    model.save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        loaded = Pretrained.load(tmp_path, fallback="torchax", dtype="float32", param_dtype=stored)
    assert type(loaded.model).__name__ == module

    params = {name: jnp.asarray(leaf) for name, leaf in loaded.variables["params"].items()}
    dew_fn = loss_and_gradients(loaded, model, params)

    reference_model = copy.deepcopy(model).float()

    @as_given
    def reference_fn(ids, cotangent):
        return torch_step(reference_model, ids, cotangent, getattr(torch, stored))

    # Truth: the same weights in a model built in float64, its float32 pins
    # (the loss's logits.float(), an RMS norm's upcast) widened and its
    # rotary tables rebuilt.
    with float64():
        wide_model = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                                   attn_implementation="eager").eval()
        wide_model.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide_model, ids, cotangent, torch.float64)

    dew = dew_fn(tokens, np.float32(1))
    assert_as_exact(dew_fn, reference_fn, token_draws(tokens), f"torchax {head} LM step", seeds=HEAD_SEEDS,
                    truth_fn=truth_fn)
    if head in ("zero bias", "bias"):
        assert np.abs(dew["lm_head.bias"]).max() > 0


COHERE = {**TINY, "num_key_value_heads": 2}
"""A tiny Cohere: parallel attention and feed-forward under one bias-free layer norm, rotary pairs
interleaved and a scaled head, a type Dew registers no family for and no registered family's
convention computes."""
UNREGISTERED_SEEDS = 256
"""The unregistered type's check-1 seeds, sized by `seeds_for` on armada."""


def saved_cohere(directory):
    """A tiny Cohere saved to `directory`, and the torch model it holds."""
    torch.manual_seed(0)
    model = transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE)).eval()
    model.save_pretrained(directory)
    return model


def test_an_unregistered_causal_lm_loads_as_transformers_own_forward(tokens, tmp_path):
    """A causal model_type Dew registers no family for, which no registered family's convention
    computes, loads without `fallback` as tier 3, warning so (`TransformersTierWarning`), its every
    layer's attention computed by Dew's, as its layers all ask transformers' attention interface:
    its LM loss and the gradient of every parameter are as exact as transformers' own over the same
    stored weights, measured from transformers in float64 (check 1)."""
    model = saved_cohere(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    assert loaded.model.graph.dew_attention

    dew_fn = loss_and_gradients(loaded, model, {name: jnp.asarray(leaf)
                                                for name, leaf in loaded.variables["params"].items()})
    reference = copy.deepcopy(model)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.float64)

    assert_as_exact(dew_fn, as_given(lambda ids, cotangent: torch_step(reference, ids, cotangent)),
                    token_draws(tokens), "tier 3 cohere LM step", seeds=UNREGISTERED_SEEDS, truth_fn=truth_fn)


QWEN3_NEXT = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 16, "intermediate_size": 96, "vocab_size": 256, "max_position_embeddings": 64,
              "tie_word_embeddings": False, "pad_token_id": 0, "linear_num_key_heads": 2,
              "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 8,
              "linear_conv_kernel_dim": 4, "layer_types": ["linear_attention", "full_attention"],
              "mlp_only_layers": [0, 1], "partial_rotary_factor": 0.5}
"""A dense hybrid Qwen3-Next: a gated delta net beside a full attention layer, each with an RMSNorm pair
and a gated MLP."""


def test_a_tier_3_sources_norms_products_and_delta_rule_run_dews_kernels_as_exact_as_transformers(
        tokens, tmp_path):
    """A source taken to tier 3 (`fallback='torchax'`) routes the parts Dew computes by kernels of its own
    through them (`kernel_parts`, row 13044): its RMSNorms (Dew's fused norm), its gated MLPs' SiLU products
    (Dew's fused SwiGLU) and its delta net's chunked rule (Dew's chunked recurrence), each identified by its
    code; its LM loss and every parameter's gradient are as exact as transformers' own over the same
    weights, measured from transformers in float64 (check 1)."""
    torch.manual_seed(0)
    model = transformers.Qwen3NextForCausalLM(transformers.Qwen3NextConfig(**QWEN3_NEXT)).eval()
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    ran = loaded.model.graph.module._model
    layer = ran.model.layers[0]
    routed = [layer.input_layernorm, layer.post_attention_layernorm, layer.mlp, layer.linear_attn,
              ran.model.norm]
    assert all("forward" in vars(module) for module in routed)
    dew_fn = loss_and_gradients(loaded, model, {name: jnp.asarray(leaf)
                                                for name, leaf in loaded.variables["params"].items()})
    reference = copy.deepcopy(model)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.float64)

    assert_as_exact(dew_fn, as_given(lambda ids, cotangent: torch_step(reference, ids, cotangent)),
                    token_draws(tokens), "tier 3 Qwen3-Next LM step", seeds=UNREGISTERED_SEEDS,
                    truth_fn=truth_fn)


def test_a_tier_3_offset_norm_adds_its_offset_in_float32_as_its_source_does():
    """A bf16 Qwen3-Next RMSNorm (Gemma's `(1 + w)` by code) routed through Dew's fused norm
    (`kernel_parts`) adds its offset to its float32 weight, as its forward's `1.0 + self.weight.float()`
    does: an input `[1, 0]` under a weight `[2^-8, 0]` gives the source's own `1.421875` first, bit for bit,
    where the bf16 add rounded `1 + 2^-8` to 1 and gave `1.4140625` (row 13044's review)."""
    import torchax
    from torchax.interop import jax_view
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm

    from dew.interop.torchax_kernels import kernel_parts

    class Held(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = transformers.Qwen3NextConfig(hidden_size=2)
            self.norm = Qwen3NextRMSNorm(2).to(torch.bfloat16)

    held, source = Held(), Qwen3NextRMSNorm(2).to(torch.bfloat16)
    for norm in (held.norm, source):
        norm.weight.data = torch.tensor([2.0 ** -8, 0.0], dtype=torch.bfloat16)
    kernel_parts(held)
    assert "forward" in vars(held.norm)
    given = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
    with torch.no_grad():
        expected = source(given).float().numpy()
    env = torchax.default_env()
    with env, torch.no_grad():
        norm = held.norm.to("jax")
        got = np.asarray(jax_view(norm(given.to("jax"))).astype(jnp.float32))
    np.testing.assert_array_equal(got, expected)
    assert float(expected[0, 0]) == 1.421875


def test_tier_3_leaves_the_mlps_its_swiglu_does_not_compute_as_their_source_writes_them():
    """Gated MLPs `kernel_parts` recognizes by code but whose projections or arithmetic its SwiGLU does not
    take keep their own forwards: GLM-4's packed `gate_up_proj` and LFM2's `w1`, `w3`, `w2`, where the
    rewrite raised as it looked up Llama's names (row 13044's review)."""
    from dew.interop.torchax_kernels import kernel_parts

    tiny = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "intermediate_size": 48, "vocab_size": 64, "pad_token_id": 0}
    glm = transformers.Glm4ForCausalLM(transformers.Glm4Config(**tiny))
    lfm = transformers.Lfm2ForCausalLM(transformers.Lfm2Config(**tiny, layer_types=["full_attention"]))
    for model, mlp in ((glm, glm.model.layers[0].mlp), (lfm, lfm.model.layers[0].feed_forward)):
        kernel_parts(model)
        assert "forward" not in vars(mlp), type(mlp).__name__


QUALIFIED_SEEDS = 64
"""The qualified source's check-1 seeds."""


def test_a_source_whose_probe_cannot_run_qualifies_on_its_full_config_and_runs_as_transformers(tmp_path):
    """A BERT decoder of 8 positions, which the probe's 16 tokens outrun (`verify.ProbeUnavailable`),
    qualifies for tier 3 on its full config with no weights read (`torchax_fallback.qualified`, ledger
    1595): its forward, traced over abstract weights, runs Dew's attention in each layer with a mask
    Dew's causal visibility reproduces and is causal by its program (`sequence_causality`). It loads,
    warning so, each program it runs proven causal before it runs (`TorchGraph.certify`), and its logits
    over rows of its 8 positions are transformers' own (check 1, float64)."""
    torch.manual_seed(0)
    config = transformers.BertConfig(**{**TINY, "max_position_embeddings": 8}, is_decoder=True)
    model = transformers.BertLMHeadModel(config).eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    assert loaded.model.graph.dew_attention
    forward = jax.jit(lambda ids: loaded.model.apply(loaded.variables, ids))
    wide = float64_twin(model, lambda: transformers.BertLMHeadModel(config).to(torch.float64)).eval()

    def draw(seed):
        rows = np.random.default_rng([0x1595, seed]).integers(0, TINY["vocab_size"], (2, 8))
        return (rows.astype(np.int32),)

    assert_as_exact(as_given(lambda ids: np.asarray(forward(jnp.asarray(ids)), np.float64)),
                    as_given(lambda ids: torch_logits(model, ids)), draw, "qualified bert logits",
                    seeds=QUALIFIED_SEEDS, truth_fn=as_given(lambda ids: torch_logits(wide, ids)))
    forward(jnp.zeros((1, 5), jnp.int32))
    certified = loaded.model.graph.certified
    assert len(certified) == 2 and all(refusal is None for refusal in certified.values())


PACKED_SEEDS = {"cohere": 256, "cohere2": 256}
"""Each model's packed rows' check-1 seeds, sized by `seeds_for` on armada."""

PACKED_MODELS = {
    "cohere": lambda: transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE)),
    "cohere2": lambda: transformers.Cohere2ForCausalLM(transformers.Cohere2Config(
        **COHERE, sliding_window=4, layer_types=["sliding_attention", "full_attention"])),
}
"""Unregistered types tier 3 runs on Dew's attention: Cohere's every layer full, Cohere 2's first a
window of 4 keys, which counts each document's real tokens."""


def packed_rows(seed):
    """Two rows of SEQ + 1 token ids: a drawn run of padding first, numbered with the first document but
    no real token, then two documents cut at a drawn place, the second holding a padding slot among
    its tokens; their documents, validity, and the loss's cotangent, one."""
    rng = np.random.default_rng([0xBAC, seed])
    ids = rng.integers(0, TINY["vocab_size"], (2, SEQ + 1)).astype(np.int32)
    places = np.arange(SEQ + 1)[None, :]
    lead = rng.integers(0, 3, (2, 1))
    cuts = rng.integers(lead + 3, SEQ - 5)
    gaps = rng.integers(cuts + 2, SEQ - 1)
    segments = np.where(places < cuts, 1, 2).astype(np.int32)
    valid = (places >= lead) & (places != gaps)
    return ids, segments, valid, np.float32(1)


def documents_alone(model, ids, segments, valid, cotangent, stored=torch.float32):
    """transformers' run of each document's real tokens on its own: the mean next-token loss over the
    targets `LMObjective` scores in the rows, a real token following the real one beside it in the same
    document, and each parameter's gradient under the cotangent (`torch_with_gradients`)."""
    entry = torch.float64 if next(model.parameters()).dtype == torch.float64 else torch.float32
    weights = {name: parameter.detach().to(entry).numpy() for name, parameter in model.named_parameters()}
    runs = []
    for row in range(ids.shape[0]):
        for document in np.unique(segments[row][valid[row]]):
            at = np.flatnonzero((segments[row] == document) & valid[row])
            run = torch.from_numpy(ids[row, at].astype(np.int64))[None]
            runs.append((run, torch.from_numpy(np.flatnonzero(np.diff(at) == 1))))

    def loss(params):
        total = sum(torch.nn.functional.cross_entropy(
            torch.func.functional_call(model, params, (run,)).logits[0, :-1][scored], run[0, 1:][scored],
            reduction="sum") for run, scored in runs)
        return total / sum(len(scored) for _, scored in runs)

    value, gradients = torch_with_gradients(loss)(weights, cotangent)
    return {"loss": np.asarray([value], np.float64)} | {
        name: torch.from_numpy(gradient).to(stored).double().numpy() for name, gradient in gradients.items()}


@pytest.mark.parametrize("family", sorted(PACKED_MODELS))
def test_a_packed_row_trains_each_document_as_transformers_runs_it_alone(family, tmp_path):
    """On Dew's attention a tier-3 model trains on packed rows with padding: each document attends
    within its real tokens, a window counting them alone, and rotates from its own first, so
    `LMObjective`'s loss over the rows and every parameter's gradient are as exact as transformers'
    run of each document's real tokens on its own, measured from that run in float64 (check 1)."""
    torch.manual_seed(0)
    model = PACKED_MODELS[family]().eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    assert loaded.model.graph.dew_attention
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)
    names = [name for name, _ in model.named_parameters()]

    @jax.jit
    def stepped(params, ids, segments, valid, cotangent):
        def loss(params):
            laid = coordinates(segments=segments, valid=valid)
            stats, _ = objective.loss({**loaded.variables, "params": params},
                                      {"text": ids, "text_coordinates": laid},
                                      Step(step=jnp.int32(0), key=jax.random.key(1), ema=None))
            return objective.reduce_loss(stats)[0]
        value, gradients = with_gradients(loss)(params, cotangent)
        return {"loss": value[None]} | {name: gradients[name] for name in names}

    def ours(ids, segments, valid, cotangent):
        return stepped(loaded.variables["params"], jnp.asarray(ids), jnp.asarray(segments),
                       jnp.asarray(valid), cotangent)

    reference = copy.deepcopy(model)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager")
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth(ids, segments, valid, cotangent):
        with float64():
            return documents_alone(wide, ids, segments, valid, cotangent, torch.float64)

    @as_given
    def theirs(ids, segments, valid, cotangent):
        return documents_alone(reference, ids, segments, valid, cotangent)

    assert_as_exact(ours, theirs, packed_rows, f"tier 3 {family} packed rows", seeds=PACKED_SEEDS[family],
                    truth_fn=truth)


def test_a_training_call_that_drops_attention_needs_a_dropout_rng(tmp_path):
    """Dew's attention draws a training call's attention dropout from the call's 'dropout' rng, so one
    given none is refused rather than run without the dropout the model asks for."""
    torch.manual_seed(0)
    config = transformers.CohereConfig(**COHERE, attention_dropout=0.1)
    transformers.CohereForCausalLM(config).save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    ids = jnp.asarray(packed_rows(0)[0])
    with pytest.raises(ValueError):
        loaded.model.apply(loaded.variables, ids, train=True, method="logits")
    trained = loaded.model.apply(loaded.variables, ids, train=True, method="logits",
                                 rngs={"dropout": jax.random.key(0)})
    assert np.all(np.isfinite(np.asarray(trained)))


DROPPING_SEEDS = 8
"""The dropping call's check-1 seeds, sized by `seeds_for` on armada."""


def test_a_training_call_that_drops_attention_reads_each_documents_real_tokens(tmp_path):
    """A training call that drops attention probabilities reads the keys an eval call does: over packed
    rows with padding among their tokens, Cohere 2's window counts each document's real tokens.
    Dropping one probability in a billion keeps every one in all but a billionth of draws, so the
    training call's logits on the real tokens are as exact as transformers' eval of each document's
    real tokens on its own, from its float64 run (check 1)."""
    torch.manual_seed(0)
    model = transformers.Cohere2ForCausalLM(transformers.Cohere2Config(
        **COHERE, sliding_window=4, layer_types=["sliding_attention", "full_attention"],
        attention_dropout=1e-9)).eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")

    @jax.jit
    def trained(ids, segments, valid):
        logits = loaded.model.apply(loaded.variables, ids, train=True,
                                    coordinates=coordinates(ids.shape, segments=segments, valid=valid),
                                    method="logits", rngs={"dropout": jax.random.key(5)})
        return {"logits": jnp.where(valid[..., None], logits, 0)}

    def ours(ids, segments, valid, _):
        return trained(jnp.asarray(ids), jnp.asarray(segments), jnp.asarray(valid))

    def alone(model, ids, segments, valid):
        logits = np.zeros((*ids.shape, TINY["vocab_size"]))
        with torch.no_grad():
            for row in range(ids.shape[0]):
                for document in np.unique(segments[row][valid[row]]):
                    at = np.flatnonzero((segments[row] == document) & valid[row])
                    run = torch.from_numpy(ids[row, at].astype(np.int64))[None]
                    logits[row, at] = model(run).logits[0].double()
        return {"logits": logits}

    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth(ids, segments, valid, _):
        with float64():
            return alone(wide, ids, segments, valid)

    assert_as_exact(ours, as_given(lambda ids, segments, valid, _: alone(model, ids, segments, valid)),
                    packed_rows,
                    "tier 3 cohere2 dropping call", seeds=DROPPING_SEEDS, truth_fn=truth)


def test_a_probe_whose_attention_logits_lie_far_apart_reads_its_causal_mask():
    """Seed-OSS-36B's release (tests/test_verified_mapping.py's) on the probe's shrunken config: its random
    weights put a row's attention logits over 120 apart, where float32 rounds the softmax weight of a key
    its mask keeps to zero, and every layer's mask is still causal, so tier 3 runs it on Dew's attention
    (`admitted`)."""
    from test_verified_mapping import SEED_OSS

    from dew.interop import verify
    from dew.interop.torchax_fallback import admitted

    source = verify.ModelSource("seed_oss")
    fields = verify.shallow(source, verify.shrink(SEED_OSS, source))
    admission = admitted(verify.Unmapped("seed_oss", {}, {**fields, "model_type": "seed_oss"}))
    assert admission.attends, admission.why


@attending("reference")
def test_a_type_whose_attention_asks_no_interface_runs_its_own_and_reads_no_packing(tmp_path):
    """OpenAI GPT's layers compute their attention in their own code, asking transformers' attention
    interface nothing: the torchax route, which a load asks for though the type has a family of its own,
    runs that attention as transformers does, so it runs no Dew kernel (`TorchGraph.dew_attention`) and
    reads no packed rows (`Lacks`)."""
    torch.manual_seed(0)
    config = transformers.OpenAIGPTConfig(n_embd=64, n_layer=2, n_head=4, vocab_size=TINY["vocab_size"],
                                          n_positions=64)
    transformers.OpenAIGPTLMHeadModel(config).save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    assert not loaded.model.graph.dew_attention
    ids, segments, _, _ = packed_rows(0)
    with pytest.raises(Lacks):
        loaded.model.apply(loaded.variables, jnp.asarray(ids), segment_ids=jnp.asarray(segments),
                           method="logits")


@pytest.mark.parametrize("route", ["tier 3", "fallback"])
def test_a_load_without_weights_reads_none_and_states_their_shapes(route, tmp_path):
    """Without its weights a tier-3 source is built from its config alone, its weight files never read
    (here removed), and its variables state every leaf's shape and dtype as the load with weights
    holds it: what a run resuming from its own checkpoint builds its state around. The explicit route
    and the automatic one read it alike."""
    import shutil

    torch.manual_seed(0)
    transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE)).save_pretrained(tmp_path / "whole")
    options = {"fallback": "torchax"} if route == "fallback" else {}
    with pytest.warns(TransformersTierWarning):
        whole = Pretrained.load(tmp_path / "whole", dtype="float32", **options)
    shutil.copytree(tmp_path / "whole", tmp_path / "shapes")
    for weights in (tmp_path / "shapes").glob("*.safetensors"):
        weights.unlink()
    with pytest.warns(TransformersTierWarning):
        shapes = Pretrained.load(tmp_path / "shapes", dtype="float32", weights=False, **options)
    assert type(shapes.model) is type(whole.model)
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes.variables) == jax.tree.map(
        lambda leaf: (leaf.shape, jnp.dtype(leaf.dtype)), whole.variables)
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(shapes.variables))


_SHAPES = """
import json
import sys
import warnings
import jax
from dew.interop import Pretrained
warnings.simplefilter("ignore")
loaded = Pretrained.load("dew/tiny-cohere", dtype="float32", fallback="torchax", weights=False)
print(json.dumps(jax.tree.map(lambda leaf: [list(leaf.shape), str(leaf.dtype)], loaded.variables)))
"""


def test_a_shapes_only_fallback_load_reads_no_weights_from_the_hub(tmp_path):
    """`fallback='torchax'` without weights reads metadata alone: from a Hub cache holding the
    commit's metadata and not its weight files, offline, it states every leaf's shape and dtype
    as the load with weights holds it, as a run resuming from its own checkpoint needs."""
    import json
    import os
    import subprocess
    import sys

    from interop_support import hub_cache

    torch.manual_seed(0)
    transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE)).save_pretrained(tmp_path / "whole")
    with pytest.warns(TransformersTierWarning):
        whole = Pretrained.load(tmp_path / "whole", dtype="float32", fallback="torchax")
    hub_cache(tmp_path / "hub", "dew/tiny-cohere", tmp_path / "whole")
    for weights in (tmp_path / "hub").rglob("*.safetensors"):
        weights.unlink()
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1", "JAX_PLATFORMS": "cpu"}
    run = subprocess.run([sys.executable, "-c", _SHAPES], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout.splitlines()[-1]) == jax.tree.map(
        lambda leaf: [list(leaf.shape), str(jnp.dtype(leaf.dtype))], whole.variables)


@pytest.mark.parametrize("route", ["tier 3", "fallback"])
def test_a_selected_folder_loads_its_own_model_through_tier_3(route, tmp_path):
    """A causal LM stored in a folder below the source's root, selected by `subfolder`, loads the
    folder's own weights through tier 3, whichever route takes it: the logits are the folder
    model's as loaded from the folder itself."""
    torch.manual_seed(0)
    model = transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE))
    model.save_pretrained(tmp_path / "root" / "lm")
    options = {"fallback": "torchax"} if route == "fallback" else {}
    with pytest.warns(TransformersTierWarning):
        selected = Pretrained.load(tmp_path / "root", subfolder="lm", dtype="float32", **options)
    with pytest.warns(TransformersTierWarning):
        direct = Pretrained.load(tmp_path / "root" / "lm", dtype="float32", **options)
    ids = jnp.asarray(np.random.default_rng(0).integers(0, COHERE["vocab_size"], (2, 8)), jnp.int32)
    np.testing.assert_array_equal(selected.model.apply(selected.variables, ids),
                                  direct.model.apply(direct.variables, ids))


@pytest.mark.parametrize("family", ["llama", "neox"])
def test_bf16_compute_gradients_are_as_exact_as_torchs_bf16(family, tokens, tmp_path):
    """A bf16 checkpoint computing in bf16: LMObjective's loss and its gradient of every parameter
    are as exact as transformers' bf16 loss and torch autograd's gradient over the same weights,
    each measured from torch in float64 (tests/reference_error.py). A norm weight's and a bias's
    gradient is the sum over the tokens of a broadcast's cotangent, which jax sums in the
    broadcast value's dtype (jax-ml/jax#30310) and torch in fp32; summed in bf16 they sat 2.5-3
    and 3.7-4.7 times torch's distance. torchax lowers gelu, silu, the softmaxes and the layer
    norms into a bf16 rounding a step, where torch rounds each once (`_OPMATH`): the losses sat
    1.5e-4 and 1.7e-4 from float64 against torch's 3.0e-5 and 2.1e-5, and at torch's opmath
    5.4e-5 and 4.1e-5."""
    torch.manual_seed(0)
    if family == "llama":
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA))
    else:
        model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY))
    model = model.eval().to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        loaded = Pretrained.load(tmp_path, fallback="torchax", dtype="bfloat16", param_dtype="bfloat16")

    dew_fn = loss_and_gradients(loaded, model, loaded.variables["params"])

    reference_model = copy.deepcopy(model)

    @as_given
    def reference_fn(ids, cotangent):
        return torch_step(reference_model, ids, cotangent, torch.bfloat16)

    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.float64)

    assert_as_exact(dew_fn, reference_fn, token_draws(tokens), f"torchax bf16 {family} LM step",
                    seeds=BF16_SEEDS, truth_fn=truth_fn)


def test_a_bf16_tier_3_model_takes_forward_mode_through_its_forward_and_its_gradient(tokens, tmp_path):
    """A bf16 tier-3 model's forward takes forward mode, and so does the gradient of a loss over its
    logits (ledger 2653, 3039): its broadcasts, which sum their gradient in fp32 as torch does, are JAX's
    own between exact casts, which a jvp and a jvp of the gradient run through, where a custom VJP took
    no tangent: each tangent is finite and nonzero. Their accuracy is the broadcast's contract's
    (tests/test_contracts_gemm.py)."""
    torch.manual_seed(0)
    transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY)).to(torch.bfloat16).save_pretrained(
        tmp_path)
    with pytest.warns(UserWarning):
        model = Pretrained.load(tmp_path, fallback="torchax", dtype="bfloat16", param_dtype="bfloat16")
    ids = jnp.asarray(tokens[:, :SEQ])
    cotangent = jnp.asarray(np.random.default_rng(0).standard_normal((ids.shape[0], SEQ, TINY["vocab_size"])),
                            jnp.float32)

    def loss(params):
        logits = model.model.apply({**model.variables, "params": params}, ids)
        return jnp.sum(jnp.asarray(logits, jnp.float32) * cotangent)

    params = model.variables["params"]
    direction = jax.tree.map(lambda leaf: jnp.ones_like(leaf) * jnp.asarray(1e-2, leaf.dtype), params)
    value, tangent = jax.jvp(loss, (params,), (direction,))
    _, curvature = jax.jvp(jax.grad(loss), (params,), (direction,))
    assert np.isfinite(float(value)) and np.isfinite(float(tangent)) and float(tangent) != 0
    leaves = jax.tree.leaves(curvature)
    assert all(np.all(np.isfinite(np.asarray(leaf, np.float32))) for leaf in leaves)
    assert any(np.any(np.asarray(leaf, np.float32) != 0) for leaf in leaves)


def test_save_writes_the_source_names_back(source, loaded, tokens, tmp_path):
    """The saved directory is a transformers checkpoint of the given weights."""
    variables = {**loaded.variables, "params": {name: np.asarray(leaf) * 0.5
                                                 for name, leaf in loaded.variables["params"].items()}}
    loaded.save(tmp_path, variables=variables)
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    logits = np.asarray(loaded.model.apply(variables, jnp.asarray(tokens)))
    assert np.abs(logits - torch_logits(reloaded, tokens)).max() <= LOGITS


@pytest.mark.parametrize("selector", ["gguf_file", "single_file", "dduf_file"])
def test_a_payload_selector_is_refused_where_the_fallback_reads_the_repos_own_weights(source, selector):
    """The fallback builds the transformers model the repo's config.json and
    weights describe. A GGUF, single-file or DDUF selector names another
    payload, so it is refused rather than dropped."""
    with pytest.raises(ValueError):
        Pretrained.load(source[0], fallback="torchax", dtype="float32", **{selector: "model.bin"})


def test_the_output_table_scores_as_the_bf16_forward_whatever_dtype_the_states_arrive_in(source, tokens):
    """In a bf16 forward the head multiplies bf16 states by the bf16 weight and
    rounds the logits to bf16. The output table carries that compute dtype,
    so states handed to it in fp32, as a loss may hold them, score as the
    forward's own logits do: bf16 values, each within one bf16 step of the
    forward's, which sums the same products in another order.
    Under JAX's default precision, as a run's default numerics multiply."""
    with jax.default_matmul_precision(None):
        loaded = Pretrained.load(source[0], fallback="torchax", dtype="bfloat16")
        table = loaded.model.apply(loaded.variables, method="output_table")
        hidden = loaded.model.apply(loaded.variables, jnp.asarray(tokens), method="hidden_states")
        logits = np.asarray(loaded.model.apply(loaded.variables, jnp.asarray(tokens)))
        scored = np.asarray(table.logits(hidden.astype(jnp.float32)), np.float32)
        np.testing.assert_array_equal(scored, np.asarray(jnp.asarray(scored, jnp.bfloat16), np.float32))
        # A bf16 value is an fp32 one's upper 16 bits, so neighbours differ by one there.
        apart = (scored.view(np.int32) >> 16) - (logits.astype(np.float32).view(np.int32) >> 16)
        assert np.abs(apart).max() <= 1


def tied_float32(tmp_path):
    """Llama's tied head stored and computing in float32, as `TorchTableLM` loads it."""
    head_model("tied").save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        loaded = Pretrained.load(tmp_path, fallback="torchax", dtype="float32")
    assert type(loaded.model).__name__ == "TorchTableLM"
    return loaded


def test_a_float32_forward_and_its_output_table_multiply_in_ieee_float32(tokens, tmp_path):
    """A float32 torchax model that states no precision multiplies every product of its forward in IEEE
    float32, as the torch code it runs does (torch's float32 matmul, TF32 off), and its output table's
    head alike (`dew.nn.precision.exact_float32`, ledger 2500), under JAX's own default precision: the
    two reads of the same logits take the same arithmetic."""
    loaded = tied_float32(tmp_path)
    ids = jnp.asarray(tokens[:, :SEQ])
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    vocab = loaded.model.apply(loaded.variables, method="output_table").matrix.shape[0]
    for read in (lambda variables: loaded.model.apply(variables, ids),
                 lambda variables: loaded.model.apply(variables, method="output_table").logits(
                     loaded.model.apply(variables, ids, method="hidden_states"))):
        with jax.default_matmul_precision(None):
            graph = jax.make_jaxpr(read)(loaded.variables)
        products = [(equation.params["precision"],
                     any(vocab in variable.aval.shape for variable in equation.invars))
                    for equation in equations(graph) if equation.primitive.name == "dot_general"]
        assert any(head for _, head in products), products
        assert all(precision == highest for precision, _ in products), products


def test_a_float64_forwards_logits_are_as_wide_as_its_output_tables(tokens, tmp_path):
    """Under x64, a float64 torchax model's whole logits stay float64, as its output table's
    logits over the same states do (`at_least_fp32`): neither read narrows to float32."""
    loaded = tied_float32(tmp_path)
    ids = jnp.asarray(tokens[:, :SEQ])
    with jax.enable_x64(new_val=True):
        model = loaded.model.clone(dtype=jnp.float64)
        variables = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64)
                                 if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) else leaf,
                                 loaded.variables)
        direct = model.apply(variables, ids)
        hidden = model.apply(variables, ids, method="hidden_states")
        table = model.apply(variables, method="output_table").logits(hidden)
    assert direct.dtype == table.dtype == jnp.float64


TORCHAX_SEEDS = 8
"""The float32 torchax model's declared draws of token ids against torch's forward (check 1), sized by
`seeds_for` paired with the model on an A100."""


def a_float32_forwards_logits_and_its_output_tables_are_as_exact_as_torchs(tmp_path):
    """On a GPU, a float32 torchax model's own logits and its output table's over the same
    states are each on par with torch's float32 forward from torch's in float64 over drawn token
    ids (check 1), under JAX's own default precision (the test lane sets 'highest' for every
    product that states none)."""
    model = head_model("tied")
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
    wide.load_state_dict(model.state_dict())

    def draw(seed):
        return (np.random.RandomState(seed).randint(0, TINY["vocab_size"], (ROWS, SEQ)).astype(np.int32),)

    # Loaded where Dew's arm first runs, not before the site: a tier-3 load places the source's tensors on
    # the device as it loads, which a GPU tier part's prepare, its device compiling only, refuses; so the
    # prepare reaches the site (row 12869), whose eager torchax arm holds no program to compile ahead.
    held = functools.cache(lambda: tied_float32(tmp_path))

    @as_given
    def ours(ids):
        loaded = held()
        # Run as the model runs, eagerly, at JAX's default precision.
        with jax.default_matmul_precision(None):
            direct = loaded.model.apply(loaded.variables, jnp.asarray(ids))
            hidden = loaded.model.apply(loaded.variables, jnp.asarray(ids), method="hidden_states")
            table = loaded.model.apply(loaded.variables, method="output_table").logits(hidden)
        return {"forward": np.asarray(direct), "output table": np.asarray(table)}

    def torch_twice(run):
        """Torch's logits for both of Dew's leaves."""
        def both(ids):
            logits = run(np.asarray(ids))
            return {"forward": logits, "output table": logits}
        return as_given(both)

    @as_given
    def truth(ids):
        with float64(), torch.no_grad():
            return wide(torch.from_numpy(np.asarray(ids, np.int64))).logits.numpy()

    assert_as_exact(ours, torch_twice(lambda ids: torch_logits(model, ids).astype(np.float64)), draw,
                    "a float32 torchax model's logits", seeds=TORCHAX_SEEDS, truth_fn=torch_twice(truth))


STATES_SEEDS = {"cohere": 8, "cohere runs": 8, "cohere2": 8, "cohere2 keyed": 8}
"""The final states' declared check-1 seeds, sized by `seeds_for` on armada."""


def slotted_rows(seed):
    """A drawn option-slot row as a decision readout lays it: a prompt every token sees, then options
    each seeing the prompt and itself causally and no other option, positions restarting after the
    prompt for each option; its tokens, `[B, S, S]` visibility, `[B, S]` positions and `[B, S]` option slots
    (0 the prompt's, `DecisionInputs.slots`)."""
    rng = np.random.default_rng([0x1657, seed])
    prompt = int(rng.integers(3, 7))
    lengths = rng.integers(1, 4, 3)
    group = np.concatenate([np.zeros(prompt, int),
                            *[np.full(n, option + 1) for option, n in enumerate(lengths)]])
    length = len(group)
    positions = np.concatenate([np.arange(prompt), *[prompt + np.arange(n) for n in lengths]])
    order = np.arange(length)
    shared = (group[:, None] == group[None, :]) | (group[None, :] == 0)
    visible = (order[:, None] >= order[None, :]) & shared
    tokens = rng.integers(0, COHERE_VOCAB, (2, length)).astype(np.int32)
    rows = (2, length, length)
    return (tokens, np.broadcast_to(visible, rows).copy(), np.tile(positions, (2, 1)).astype(np.int32),
            np.tile(group, (2, 1)).astype(np.int32))


COHERE_VOCAB = transformers.CohereConfig(**COHERE).vocab_size


@pytest.mark.parametrize("case", sorted(STATES_SEEDS))
def test_a_tier_3_models_final_states_and_head_are_transformers(case, tmp_path):
    """A tier-3 model whose head is no plain product (Cohere's logits are scaled) gives the states its head
    reads (`hidden_states`), transformers' final normed states, under a stated visibility (an option-slot
    row's) at its tokens' positions, and its head over given states (`logits_from_hidden`), transformers'
    logits; Cohere 2's window keeps each query to the keys within it of the stated keys' positions where
    the call states them (`keyed`), and leaves the stated visibility whole where not, as Dew's own
    attention reads them; the visibility stated as the decision model states it, key runs (`runs`,
    `decision.model.key_runs`), reads as its mask. Each as exact as transformers' own float32 from its
    float64 twin (check 1), transformers given the same masks, a window's layers theirs, and position ids.
    A decision head sizes itself to the states (`DecisionModel.head_size`), which the model's
    initialization traces."""
    from dew.decision.model import DecisionModel, key_runs

    family, keyed, runs = case.split(" ")[0], case.endswith("keyed"), case.endswith("runs")
    torch.manual_seed(0)
    model = PACKED_MODELS[family]().eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    assert type(loaded.model).__name__ == "TorchCausalLM"
    assert DecisionModel.head_size(loaded.model) == (COHERE["hidden_size"], None)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    window = getattr(model.config, "sliding_window", None)

    @jax.jit
    def ours_jitted(variables, tokens, visible, positions, slots):
        keys = {"attention_key_positions": positions} if keyed else {}
        stated = ({"attention_key_runs": key_runs(slots, jnp.ones_like(slots), 3, causal=True)} if runs
                  else {"attention_pairwise_mask": visible})
        laid = coordinates(tokens.shape, positions=positions)
        hidden = loaded.model.apply(variables, tokens, coordinates=laid, method="hidden_states", **stated,
                                    **keys)
        return hidden, loaded.model.apply(variables, hidden, method="logits_from_hidden")

    @as_given
    def ours(tokens, visible, positions, slots):
        hidden, logits = ours_jitted(loaded.variables, tokens, visible, positions, slots)
        return {"states": np.asarray(hidden, np.float64), "logits": np.asarray(logits, np.float64)}

    def masks(visible, positions, dtype):
        """The additive 4D masks each layer type reads: the stated visibility, a window's layers
        within it of the keys' positions where keyed."""
        def additive(seen):
            return torch.zeros(seen.shape, dtype=dtype).masked_fill(
                torch.from_numpy(~seen), torch.finfo(dtype).min)[:, None]
        near = visible
        if keyed and window is not None:
            near = visible & (positions[:, :, None] - positions[:, None, :] < window)
        types = set(getattr(model.config, "layer_types", None) or ["full_attention"])
        return {kind: additive(near if kind == "sliding_attention" else visible) for kind in types}

    def theirs(source, dtype):
        def run(tokens, visible, positions, slots):
            del slots
            mask = masks(visible, positions, dtype)
            with torch.no_grad():
                out = source(input_ids=torch.from_numpy(tokens).long(),
                             attention_mask=mask if len(mask) > 1 else mask["full_attention"],
                             position_ids=torch.from_numpy(positions).long(), output_hidden_states=True)
            # The last of the hidden states is the final norm's output, the states the head reads.
            return {"states": out.hidden_states[-1].double().numpy(), "logits": out.logits.double().numpy()}
        return as_given(run)

    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")

    @as_given
    def truth(*inputs):
        with float64():
            return theirs(wide, torch.float64)(*inputs)

    assert_as_exact(ours, theirs(reference, torch.float32), slotted_rows, f"tier 3 final states {case}",
                    seeds=STATES_SEEDS[case], truth_fn=truth)


SLOT_TOKENIZER = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
"""The tokenizer and chat template a tier-3 slot release ships: the tiny Qwen's, byte-level."""
SLOT_HEAD = 8
SLOT_SEEDS = 128
"""The tier-3 slot release's declared check-1 seeds, sized by `seeds_for` on armada."""
PASS_ROWS = 16
"""The seeds' rows the tier-3 slot release's task scores a pass."""
SLOT_WORDS = ("refund", "late", "order", "broken", "account", "charge", "screen", "login")


def tier3_slot_release(directory):
    """A slot release (`SlotReadout`, its stored head) over a tiny Cohere, a type no registered family
    computes, so its backbone loads as tier 3, with the tiny Qwen's tokenizer and template; the Cohere
    is sized to that vocabulary and its special ids. Its torch model and its stored head."""
    text = json.loads((SLOT_TOKENIZER / "config.json").read_text())["text_config"]
    torch.manual_seed(0)
    sized = {name: text[name] for name in ("vocab_size", "pad_token_id", "bos_token_id", "eos_token_id")}
    model = transformers.CohereForCausalLM(transformers.CohereConfig(**{**COHERE, **sized})).eval()
    model.save_pretrained(directory)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(SLOT_TOKENIZER / name, directory / name)
    (directory / "readout.json").write_text(json.dumps({"readout": "head", "head_dim": SLOT_HEAD,
                                                        "n_slots": len(SLOT_WORDS)}))
    rng, width = np.random.default_rng(0x1657), COHERE["hidden_size"]
    shapes = {"slot": (len(SLOT_WORDS), width), "q.weight": (SLOT_HEAD, width),
              "k.weight": (SLOT_HEAD, width)}
    stored = {name: (rng.standard_normal(shape) * width ** -0.5).astype(np.float32)
              for name, shape in shapes.items()}
    torch.save({name: torch.from_numpy(value) for name, value in stored.items()},
               directory / "readout_head.pt")
    return model, stored


def slot_request(seed):
    """A drawn request body: a state of drawn words, and a choice among two to four drawn words."""
    rng = np.random.default_rng([0x1657, int(seed)])
    state = " ".join(str(word) for word in rng.choice(SLOT_WORDS, int(rng.integers(3, 9))))
    options = [str(word) for word in rng.choice(SLOT_WORDS, int(rng.integers(2, 5)), replace=False)]
    return {"state": state, "questions": {"pick": {"type": "choice", "instructions": "Which one?",
                                                   "criteria": dict.fromkeys(options)}}}


def test_a_slot_release_over_a_tier_3_backbone_scores_and_serves_by_transformers_states(tmp_path):
    """A slot release whose backbone no registered family computes loads it as tier 3 and decides
    over it: each option's score is the release's law (`SlotReadout`: `<slot_i, h> + <q h, k m_i> /
    sqrt(head_dim)`, `h` the answer cue's state, `m_i` the mean over option i's line) over transformers'
    own final states of the row, as exact as transformers' float32 from its float64 twin (check 1), and
    the scoring server answers a request as the task does alone. The task scores the seeds' rows sixteen
    a pass (`DecisionTask.scored`), each row scored as it is alone, as a server packs them: a pass of one
    row computes its whole declared shape, and 128 of them took a minute of the case (ledger 4375)."""
    from dew.decision import Question
    from dew.inference import ScoringServer

    model, stored = tier3_slot_release(tmp_path)
    with pytest.warns(TransformersTierWarning):
        bundle = Pretrained.load(tmp_path, dtype="float32")
    assert type(bundle.model).__name__ == "TorchCausalLM"
    task = bundle.pipeline()
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    wide = float64_twin(reference)

    def asked(request):
        return {name: Question.from_wire(wire) for name, wire in request["questions"].items()}

    def row(seed):
        request = slot_request(seed)
        [laid] = task.layout.rows(task.tokenizer, task.specials, request["state"], asked(request))
        return laid

    @functools.cache
    def passed(block: int) -> list[np.ndarray]:
        return task.scored([row(seed) for seed in range(block * PASS_ROWS, (block + 1) * PASS_ROWS)])

    @as_given
    def ours(seed):
        encoded, scores = row(seed), passed(int(seed) // PASS_ROWS)[int(seed) % PASS_ROWS]
        return {"scores": np.asarray(scores[0, :len(encoded.questions[0].options)], np.float64)}

    def theirs(source, dtype):
        def run(seed):
            encoded = row(seed)
            [question] = encoded.questions
            with torch.no_grad():
                out = source(input_ids=torch.tensor([encoded.tokens]), output_hidden_states=True)
            # The last of the hidden states is the final norm's output, the states the head reads.
            states = out.hidden_states[-1][0]
            answer = states[question.readout]
            lines = torch.stack([states[start:end].mean(0) for start, end in question.options])
            head = {name: torch.from_numpy(value).to(dtype) for name, value in stored.items()}
            scores = (head["slot"][:len(question.options)] @ answer
                      + lines @ head["k.weight"].T @ (head["q.weight"] @ answer) / math.sqrt(SLOT_HEAD))
            return {"scores": scores.double().numpy()}
        return as_given(run)

    @as_given
    def truth(seed):
        with float64():
            return theirs(wide, torch.float64)(seed)

    assert_as_exact(ours, theirs(reference, torch.float32), lambda seed: (np.asarray(seed, np.int64),),
                    "tier 3 slot release", seeds=SLOT_SEEDS, truth_fn=truth)

    request = slot_request(0)
    [alone] = task(request["state"], asked(request)).values()
    server = ScoringServer.from_task(*task.scoring())
    answered = server.submit(request)
    server.step()
    served = answered.result()["answers"]["pick"]
    assert served["choice"] == alone.choice
    rounded = [round(float(value), 4) for value in alone.probabilities]
    assert served["probabilities"] == dict(zip(alone.options, rounded, strict=True))


DECODE_SEEDS = {"cohere": 8, "cohere2": 8}
"""Each family's declared check-1 seeds for its cached logits, sized by `seeds_for` on armada."""


def test_a_tier_3_source_generates_through_the_pipeline_loader_as_its_bundle_does(tmp_path):
    """`dew.pipeline` of a tier-3 source on Dew's attention gives the text generation its loaded bundle
    describes: one greedy sample a prompt, the same tokens from the same prompts."""
    from dew.inference import pipeline
    from dew.sampling import Sampling

    torch.manual_seed(0)
    model = PACKED_MODELS["cohere"]().eval()
    # Cohere's class defaults name its full vocabulary's special tokens; this one's are inside its 256.
    for config in (model.config, model.generation_config):
        config.bos_token_id, config.eos_token_id, config.pad_token_id = 1, 2, 0
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        task = pipeline(str(tmp_path), dtype="float32")
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    prompts, greedy = [[3, 5, 7, 2], [9, 4, 6, 8]], Sampling(temperature=0.0)
    np.testing.assert_array_equal(
        task(prompts, 3, key=0, n=1, sampling=greedy).host().tokens,
        loaded.text_generation()(prompts, 3, key=0, n=1, sampling=greedy).host().tokens)


@pytest.mark.parametrize("stated", ["mask", "segments"])
@pytest.mark.parametrize("family", sorted(PACKED_MODELS))
def test_a_tier_3_model_decodes_through_dews_cache_as_transformers_runs_each_prefix(family, stated, tmp_path):
    """A tier-3 model on Dew's attention decodes through Dew's cache: a padded prompt fills its row's
    slots and each next token one more, the prompt prefilled whole or in two pieces, each piece written
    after the last's at its places in the whole prompt, and every decoded step's logits hold check 1
    against transformers' full forward of that row's prefix, each step's its own at the width it reads
    (ledger 1543; its float64 twin's one forward the truth), Cohere 2's window
    included, the padding stated by a validity mask or as the document 0 of the row's segments; its
    greedy generation's tokens are the full forward's argmax at each step."""
    from dew.inference import TextGeneration
    from dew.sampling import Sampling

    torch.manual_seed(0)
    model = PACKED_MODELS[family]().eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    assert loaded.model.max_seq_len == 16
    vocab = model.config.vocab_size
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    steps = 4

    @functools.partial(jax.jit, static_argnums=4)
    def decoded(variables, prompt, valid, continued, pieces):
        state = loaded.model.apply(variables, prompt.shape[0], method="init_cache", mutable=["cache"])[1]
        # The prompt in `pieces` calls, each writing its tokens after the last's.
        cuts = np.linspace(0, prompt.shape[1], pieces + 1).astype(int)
        # One document a row, its padding the document 0 of the row's segments where so stated, each
        # piece's places its tokens' in the whole prompt (a piece's segments alone would count from 0).
        whole = coordinates(prompt.shape, segments=valid.astype(jnp.int32), max_segments=1)
        for start, end in itertools.pairwise(cuts):
            part, held = prompt[:, start:end], valid[:, start:end]
            padding = ({"attention_mask": held} if stated == "mask" else {"coordinates": coordinates(
                part.shape, segments=held.astype(jnp.int32), positions=whole.positions[:, start:end],
                max_segments=1)})
            logits, state = loaded.model.apply({**variables, **state}, part, decode=True, mutable=["cache"],
                                               **padding)
        stepped = [logits[:, -1]]
        for step in range(steps):
            logits, state = loaded.model.apply({**variables, **state}, continued[:, step:step + 1],
                                               decode=True, mutable=["cache"])
            stepped.append(logits[:, 0])
        return jnp.stack(stepped, axis=1)

    def draw(seed):
        """Two rows of a drawn prompt, the first left-padded by a drawn count, and drawn next tokens."""
        rng = np.random.default_rng([0x1493, seed])
        prompt = rng.integers(0, vocab, (2, 6)).astype(np.int32)
        valid = np.ones((2, 6), bool)
        valid[0, :int(rng.integers(1, 4))] = False
        return prompt, valid, rng.integers(0, vocab, (2, steps)).astype(np.int32)

    @as_given
    def ours(prompt, valid, continued):
        return {f"{pieces} pieces": np.asarray(decoded(loaded.variables, prompt, valid, continued, pieces),
                                               np.float64) for pieces in (1, 2)}

    def theirs(source, precision=contextlib.nullcontext, *, stepped: bool = True):
        def forward(ids):
            with precision(), torch.no_grad():
                return source(torch.from_numpy(ids[None]).long()).logits[0].double().numpy()

        def run(prompt, valid, continued):
            rows = []
            for row in range(2):
                ids = np.concatenate([prompt[row][valid[row]], continued[row]])
                real = int(valid[row].sum())
                if stepped:
                    rows.append(np.stack([forward(ids[:real + step])[-1] for step in range(steps + 1)]))
                else:
                    rows.append(forward(ids)[real - 1:real + steps])
            # The same prefixes whichever way the prompt was prefilled.
            return dict.fromkeys(("1 pieces", "2 pieces"), np.stack(rows))
        return as_given(run)

    assert_as_exact(ours, theirs(reference), draw, f"{family} cached logits ({stated})",
                    seeds=DECODE_SEEDS[family], truth_fn=theirs(wide, float64, stepped=False))

    # The rows' coordinates state the same validity and positions as their separate fields.
    prompt, valid, _ = draw(0)
    places = np.maximum(np.cumsum(valid, axis=1) - 1, 0).astype(np.int32)

    def prefilled(**fields):
        cache = loaded.model.apply(loaded.variables, 2, method="init_cache", mutable=["cache"])[1]
        return loaded.model.apply({**loaded.variables, **cache}, prompt, decode=True, mutable=["cache"],
                                  **fields)[0]

    np.testing.assert_array_equal(
        prefilled(coordinates=coordinates(prompt.shape, valid=valid, positions=places)),
        prefilled(attention_mask=valid, positions=places))

    prompt, _, _ = draw(0)
    task = TextGeneration(loaded.model, loaded.variables, sampling=Sampling(temperature=0.0))
    generated = np.asarray(task(prompt.tolist(), steps, key=0).tokens)
    assert (generated[:, :prompt.shape[1]] == prompt).all()
    full = np.asarray(loaded.model.apply(loaded.variables, jnp.asarray(generated)))
    np.testing.assert_array_equal(generated[:, prompt.shape[1]:], full[:, prompt.shape[1] - 1:-1].argmax(-1))


def test_a_tier_3_model_on_transformers_attention_refuses_a_cache(tmp_path):
    """A tier-3 model on transformers' own attention has no cache Dew's attention writes: opening one
    is refused as the capability it lacks."""
    model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY)).eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    with pytest.raises(Lacks):
        loaded.model.apply(loaded.variables, 2, method="init_cache", mutable=["cache"])


def test_a_tier_3_source_generates_and_serves_as_a_native_decoder_does(tmp_path):
    """A tier-3 source on Dew's attention gives the text generation task a native decoder's does
    (`text_generation`, which `dew.pipeline` builds), and a server over that task draws the task's
    own tokens for a request."""
    from dew.inference import Server
    from dew.sampling import Sampling

    torch.manual_seed(0)
    PACKED_MODELS["cohere"]().eval().save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=64)
    task = dataclasses.replace(loaded.text_generation(), sampling=Sampling(temperature=0, eos_token_ids=None))
    prompt = np.asarray([5, 7, 11], np.int32)
    direct = task(prompt[None], 6, key=0)
    server = Server.from_task(task, slots=2, capacity=64)
    ticket = server.submit(prompt, 6, key=0)
    server.run()
    np.testing.assert_array_equal(np.asarray(ticket.result().tokens), np.asarray(direct.tokens))


def test_a_tier_3_models_cache_holds_the_context_its_config_class_reads(tmp_path):
    """A source that states its context under another name (CTRL's `n_positions`, which its config
    class reads as `max_position_embeddings`) decodes within that context: its cache's slots."""
    model = transformers.CTRLLMHeadModel(transformers.CTRLConfig(
        n_positions=32, n_embd=64, n_layer=2, n_head=4, dff=128, vocab_size=256)).eval()
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    assert loaded.model.max_seq_len == 32


def _moving_ropes() -> dict:
    """Cohere's rotary as LongRoPE and as dynamic NTK, each switching past an original context of 8
    positions of a 32-position model: the rope_parameters transformers' rotary recomputes from each
    call's positions (`dynamic_rope_update`)."""
    pairs = COHERE["hidden_size"] // COHERE["num_attention_heads"] // 2
    rng = np.random.default_rng(0x1493)
    return {
        "longrope": {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 8,
                     "short_factor": (1 + rng.random(pairs)).tolist(),
                     "long_factor": (2 + 4 * rng.random(pairs)).tolist()},
        "dynamic": {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 3.0},
        # LongRoPE at a stated zero amplitude, which transformers' validator admits.
        "longrope-silent": {"rope_type": "longrope", "rope_theta": 10000.0,
                            "original_max_position_embeddings": 8, "attention_factor": 0.0,
                            "short_factor": (1 + rng.random(pairs)).tolist(),
                            "long_factor": (2 + 4 * rng.random(pairs)).tolist()},
    }


def _moving_model(rope: str):
    fields = {**COHERE, "max_position_embeddings": 8 if rope == "dynamic" else 32,
              "rope_parameters": _moving_ropes()[rope]}
    torch.manual_seed(0)
    return transformers.CohereForCausalLM(transformers.CohereConfig(**fields)).eval()


MOVING_SEEDS = {"longrope documents": 8, "dynamic documents": 8, "longrope-silent documents": 8,
                "longrope steps": 8, "dynamic steps": 8}
"""The functional rotaries' declared check-1 seeds, sized by `seeds_for` on armada."""


@pytest.mark.parametrize("rope", ["longrope", "dynamic", "longrope-silent"])
def test_a_rotary_that_recomputes_its_tables_runs_each_packed_document_as_transformers_does(rope, tmp_path):
    """A source whose rotary transformers recomputes from each call's positions (LongRoPE's tables
    switching, dynamic NTK's base growing, past the original context) runs in tier 3 with those tables
    computed in the trace from each document's reach (`functional_rotaries`): a packed row of a document
    within the original context and one past it holds check 1, each document against transformers'
    forward of it alone."""
    model = _moving_model(rope)
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32")
    assert loaded.model.cache_rebuild_position == (None if rope == "dynamic" else 8)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    lengths = (5, 13)
    forward = jax.jit(lambda variables, tokens, segments: loaded.model.apply(variables, tokens,
                                                                             segment_ids=segments))

    def draw(seed):
        rng = np.random.default_rng([0x1494, seed])
        return (rng.integers(0, model.config.vocab_size, (1, sum(lengths))),)

    segments = np.concatenate([np.full(length, index + 1) for index, length in enumerate(lengths)])[None]

    @as_given
    def ours(tokens):
        return np.asarray(forward(loaded.variables, tokens.astype(np.int32), segments), np.float64)

    def theirs(source, precision=contextlib.nullcontext):
        def run(tokens):
            rows, start = [], 0
            for length in lengths:
                alone = copy.deepcopy(source)
                with precision(), torch.no_grad():
                    rows.append(alone(torch.from_numpy(tokens[:, start:start + length]).long()).logits
                                .double().numpy())
                start += length
            return np.concatenate(rows, axis=1)
        return as_given(run)

    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    assert_as_exact(ours, theirs(reference), draw, f"{rope} documents",
                    seeds=MOVING_SEEDS[f"{rope} documents"], truth_fn=theirs(wide, float64))


@pytest.mark.parametrize("rope", ["longrope", "dynamic"])
def test_a_rotary_that_recomputes_its_tables_decodes_as_transformers_generates(rope, tmp_path):
    """A recomputing rotary decodes through Dew's cache as transformers' own generation runs it: each
    call's new tokens rotate by the tables of the row's furthest token, the cached keys keeping theirs
    (LongRoPE's rebuild past its original context is the sampler's, `cache_rebuild_position`). Two rows
    of unequal prompts, the first left-padded, decode across the original context, every step's logits
    holding check 1 against transformers' incremental forward of each row alone."""
    model = _moving_model(rope)
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    steps, vocab = 6, model.config.vocab_size

    @jax.jit
    def decoded(variables, prompt, valid, continued):
        cache = loaded.model.apply(variables, prompt.shape[0], method="init_cache", mutable=["cache"])[1]
        logits, state = loaded.model.apply({**variables, **cache}, prompt, decode=True, attention_mask=valid,
                                           mutable=["cache"])
        stepped = [logits[:, -1]]
        for step in range(steps):
            logits, state = loaded.model.apply({**variables, **state}, continued[:, step:step + 1],
                                               decode=True, mutable=["cache"])
            stepped.append(logits[:, 0])
        return jnp.stack(stepped, axis=1)

    def draw(seed):
        rng = np.random.default_rng([0x1495, seed])
        prompt = rng.integers(0, vocab, (2, 6)).astype(np.int32)
        valid = np.ones((2, 6), bool)
        valid[0, :2] = False
        return prompt, valid, rng.integers(0, vocab, (2, steps)).astype(np.int32)

    @as_given
    def ours(prompt, valid, continued):
        return np.asarray(decoded(loaded.variables, prompt, valid, continued), np.float64)

    def theirs(source, precision=contextlib.nullcontext):
        def run(prompt, valid, continued):
            rows = []
            for row in range(2):
                alone = copy.deepcopy(source)
                with precision(), torch.no_grad():
                    first = torch.from_numpy(prompt[row][valid[row]][None]).long()
                    out = alone(input_ids=first, use_cache=True)
                    logits = [out.logits[0, -1]]
                    for step in range(steps):
                        out = alone(input_ids=torch.from_numpy(continued[row, step:step + 1][None]).long(),
                                    past_key_values=out.past_key_values, use_cache=True)
                        logits.append(out.logits[0, -1])
                rows.append(torch.stack(logits).double().numpy())
            return np.stack(rows)
        return as_given(run)

    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    assert_as_exact(ours, theirs(reference), draw, f"{rope} steps", seeds=MOVING_SEEDS[f"{rope} steps"],
                    truth_fn=theirs(wide, float64))


LONGCAT = {"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "num_layers": 2,
           "num_attention_heads": 4, "max_position_embeddings": 64, "ffn_hidden_size": 96, "q_lora_rank": 32,
           "kv_lora_rank": 16,
           "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "head_dim": 8, "v_head_dim": 8, "moe_topk": 2,
           "n_routed_experts": 4, "zero_expert_num": 2, "expert_ffn_hidden_size": 32,
           "routed_scaling_factor": 2.0, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": None}
"""A tiny Longcat Flash: routed experts beside identity ('zero') experts, which transformers runs as a
Python loop over the experts a call routes to (`_LOOPED_EXPERTS`)."""
LONGCAT_SEEDS = 8
"""Longcat's declared check-1 seeds, sized by `seeds_for` on armada."""


def torch_arm(source, precision=contextlib.nullcontext):
    """`source`'s float64 logits over drawn ids (`as_given`, `torch_logits`) run under `precision`: a
    check-1 reference or truth arm of a torch model."""
    def run(ids):
        with precision():
            return torch_logits(source, ids)
    return as_given(run)


def _longcat(tmp_path, config: dict, **load):
    """A tiny Longcat Flash of `config` loaded in tier 3 with `load`, its eager copy and its float64 twin,
    and its logits' arms: `ours(tokens)` from the loaded model, `theirs(source, precision)` from a source."""
    torch.manual_seed(0)
    model = transformers.LongcatFlashForCausalLM(transformers.LongcatFlashConfig(**config)).eval()
    model.save_pretrained(tmp_path)
    # The tier by the load's result: its warning went unseen in listed-file runs (row 1728).
    loaded = Pretrained.load(tmp_path, dtype="float32", **load)
    assert isinstance(loaded, PretrainedFallback)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    forward = jax.jit(loaded.model.apply)

    @as_given
    def ours(tokens):
        return np.asarray(forward(loaded.variables, tokens), np.float64)


    return model, reference, wide, ours, torch_arm


def test_experts_transformers_loops_over_run_at_static_shapes_as_transformers_computes_them(tmp_path):
    """Longcat Flash's experts, which transformers runs as a loop whose shapes the routing decides, run in
    tier 3 at static shapes (`functional_experts`): its logits over drawn ids, among whose routes identity
    experts are, hold check 1 against transformers' forward, its float64 twin the truth."""
    model, reference, wide, ours, theirs = _longcat(tmp_path, LONGCAT)
    routes = []
    hook = model.model.layers[0].mlp.experts.register_forward_hook(
        lambda module, inputs, output: routes.append(inputs[1].clone()))
    draw = token_draw(0x1496, LONGCAT["vocab_size"], (2, 12))
    theirs(model)(*draw(0))
    hook.remove()
    identity = routes[0] >= LONGCAT["n_routed_experts"]
    assert identity.any() and not identity.all()
    assert_as_exact(ours, theirs(reference), draw, "longcat logits", seeds=LONGCAT_SEEDS,
                    truth_fn=torch_arm(wide, float64))


QWEN3_NEXT_GPU = {**QWEN3_NEXT, "hidden_size": 256, "head_dim": 64, "intermediate_size": 512,
                  "linear_key_head_dim": 128, "linear_value_head_dim": 128}
"""`QWEN3_NEXT` at widths the GPU's kernels take (the delta net's heads of 128, its port's), bf16."""

DELTA_LAUNCHES = ("recurrence", "fla_")
"""The delta rule's kernels' launch names: the recurrence template's (`templates.recurrence`) and fla's port's
(`fla_gdn`)."""


def a_bf16_tier_three_qwen3_next_steps_through_dews_native_kernels(tmp_path):
    """On a Hopper, a bf16 Qwen3-Next taken to tier 3 (`kernel_parts`, row 13044) steps through Dew's native
    kernels where a native model's would: its RMSNorms' fused norm (`rms_norm_forward`, its backward), its
    gated MLPs' fused SiLU product (`swiglu_forward`, its backward) and its delta net's chunked rule's
    kernels (the recurrence template's or fla's port's, `DELTA_LAUNCHES`) forward and backward, over the
    projections' bf16 operands as a native layer hands them over (row 13280); and its LM loss and every
    parameter's gradient are as exact as transformers' own bf16 step from its float64 twin (check 1), where
    the CPU's float32 witness reaches XLA's arithmetic alone."""
    from jax.core import ShapedArray

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.programs import equations

    torch.manual_seed(0)
    model = transformers.Qwen3NextForCausalLM(transformers.Qwen3NextConfig(**QWEN3_NEXT_GPU)).eval()
    model.save_pretrained(tmp_path)
    # Held on the host (`on_host`): a GPU tier part's prepare, its device compiling only, places nothing
    # (bible §8), so it traces and lowers the step below and reaches the check-1 site, whose run places each
    # call's operands as a host tree's are.
    loaded = Pretrained.load(tmp_path, dtype="bfloat16", fallback="torchax", on_host=True)
    params = dict(loaded.variables["params"])
    tokens = np.random.default_rng(0x13280).integers(0, QWEN3_NEXT["vocab_size"], (ROWS, SEQ + 1)).astype(
        np.int32)
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)

    def loss(params):
        return objective_loss(objective, {**loaded.variables, "params": params}, tokens, scalar=True)

    step = jax.jit(jax.grad(loss))
    # The queries', keys' and values' dtypes each call of the delta rule takes in the source's traced
    # forward, as the tier-3 part hands them over (its call `delta_rule`, `torchax_kernels._dew_chunk_rule`),
    # before the step's replay inlines it (`TorchGraph.traced`), its parameters at the load's bf16 as its
    # forward computes them.
    assert isinstance(loaded.model, TorchCausalLM)
    computed = {name: leaf.astype(jnp.bfloat16) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
                for name, leaf in params.items()}
    forward, _, _ = loaded.model.graph.traced(computed, loaded.variables["buffers"], tokens[:, :-1], None,
                                              train=False)
    handed = [tuple(var.aval.dtype for var in eqn.invars[:3] if isinstance(var.aval, ShapedArray))
              for eqn in equations(forward.jaxpr)
              if eqn.primitive.name == "jit" and eqn.params["name"] == "delta_rule"]
    # The kernels the lowered step calls (`kernel_calls`): a Pallas kernel's and a Mosaic GPU one's, the
    # recurrence template's launched under its `mpmd_map`, which no `pallas_call` names.
    names = sorted({call.name for call in kernel_calls(step.lower(params))
                    if call.kind in ("triton", "mosaic_gpu")})
    for kernel in ("rms_norm_forward", "rms_norm_backward", "swiglu_forward", "swiglu_backward"):
        assert any(name.startswith(kernel) for name in names), (kernel, names)
    # The delta rule takes the projections' bf16 operands, as a native layer's port does, and its kernels
    # run its step forward and backward (`DELTA_LAUNCHES`: fla's `*_bwd_*`, the template's `*_back*`).
    assert handed and set(handed) == {(jnp.dtype(jnp.bfloat16),) * 3}, handed
    delta = [name for name in names if name.startswith(DELTA_LAUNCHES)]
    assert any("bwd" in name or "back" in name for name in delta), names
    assert any(not ("bwd" in name or "back" in name) for name in delta), names
    reference = copy.deepcopy(model).to(torch.bfloat16)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.bfloat16)

    assert_as_exact(loss_and_gradients(loaded, reference, params),
                    as_given(lambda ids, cotangent: torch_step(reference, ids, cotangent, torch.bfloat16)),
                    token_draws(tokens), "tier 3 bf16 Qwen3-Next LM step", seeds=UNREGISTERED_SEEDS,
                    truth_fn=truth_fn)


def a_tier_three_source_runs_in_a_process_with_no_cpu_backend(tmp_path):
    """A tiny Longcat Flash, admitted to tier 3, loads and runs in a process of this GPU alone
    (`JAX_PLATFORMS=cuda`, no CPU backend): its admission decides its causality from its programs
    (`sequence_causality`), on no device, where it ran the probe's forwards on the host's CPU and raised
    in such a process (PM-PRODUCT-01): its logits over drawn ids, finite at the source's vocabulary."""
    torch.manual_seed(0)
    model = transformers.LongcatFlashForCausalLM(transformers.LongcatFlashConfig(**LONGCAT)).eval()
    model.save_pretrained(tmp_path / "source")
    tokens = np.random.default_rng(0x6776).integers(0, LONGCAT["vocab_size"], (2, 12)).astype(np.int32)
    np.save(tmp_path / "tokens.npy", tokens)
    script = (
        "import sys, warnings\n"
        "import jax, numpy as np\n"
        "from dew.interop import Pretrained\n"
        "assert {device.platform for device in jax.devices()} == {'gpu'}\n"
        "assert 'cpu' not in jax.config.jax_platforms\n"
        "with warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore')\n"
        "    loaded = Pretrained.load(sys.argv[1], dtype='float32')\n"
        "logits = loaded.model.apply(loaded.variables, np.load(sys.argv[2]))\n"
        "np.save(sys.argv[3], np.asarray(logits))\n")
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "source"), str(tmp_path / "tokens.npy"),
                    str(tmp_path / "logits.npy")], env={**os.environ, "JAX_PLATFORMS": "cuda"}, check=True)
    logits = np.load(tmp_path / "logits.npy")
    assert logits.shape == (*tokens.shape, LONGCAT["vocab_size"]) and np.isfinite(logits).all()


def test_a_documents_reach_is_its_largest_place_in_any_order():
    """A document's reach is the largest of its real tokens' places, which transformers' rotary reads
    as a call's largest position, whatever their order."""
    from dew.nn.inputs import document_reach

    reach = document_reach(jnp.asarray([[1, 1, 1, 0, 2, 2]]), None, jnp.asarray([[0, 9, 4, 0, 0, 1]]))
    np.testing.assert_array_equal(np.asarray(reach)[0, [0, 1, 2, 4, 5]], [9, 9, 9, 1, 1])


def test_a_longrope_tier_3_model_generates_across_its_original_context(tmp_path):
    """A tier-3 LongRoPE model generates past its original context through the sampler's rebuild
    (`cache_rebuild_position`): the crossing step recomputes the prefix at the long table, and the
    greedy tokens are the model's full forward's argmax at each step."""
    from dew.inference import TextGeneration
    from dew.sampling import Sampling

    model = _moving_model("longrope")
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    prompt = np.random.default_rng(0x1497).integers(0, model.config.vocab_size, (2, 6)).astype(np.int32)
    task = TextGeneration(loaded.model, loaded.variables, sampling=Sampling(temperature=0.0))
    generated = np.asarray(task(prompt.tolist(), 6, key=0).tokens)
    full = np.asarray(loaded.model.apply(loaded.variables, jnp.asarray(generated)))
    np.testing.assert_array_equal(generated[:, 6:], full[:, 5:-1].argmax(-1))


def test_a_rotary_whose_table_forward_is_no_cos_and_sin_layout_is_refused():
    """A rotary `dynamic_rope_update` wraps whose table forward returns no cos and sin laid out by
    frequency (DeepSeek-V2's complex `freqs_cis`) is refused by name, not computed otherwise."""
    from dew.interop.torchax_fallback import functional_rotaries

    dynamic = {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}
    config = transformers.DeepseekV2Config(**TINY, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=32,
                                           qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
                                           n_routed_experts=4, num_experts_per_tok=2,
                                           moe_intermediate_size=32, first_k_dense_replace=1,
                                           rope_parameters=dynamic)
    with pytest.raises(ValueError):
        functional_rotaries(transformers.DeepseekV2ForCausalLM(config).eval())


IDENTITY_SEEDS = 8
"""The identity-only Longcat's declared check-1 seeds, sized by `seeds_for` on armada."""


def test_identity_experts_alone_run_as_transformers_runs_them(tmp_path):
    """A Longcat Flash of identity experts alone holds no projections, and tier 3 passes each routed
    token through, weighted, as transformers does: its logits hold check 1, the float64 twin the truth."""
    _, reference, wide, ours, theirs = _longcat(
        tmp_path, {**LONGCAT, "n_routed_experts": 0, "zero_expert_num": 3}, fallback="torchax")
    assert_as_exact(ours, theirs(reference), token_draw(0x1498, LONGCAT["vocab_size"], (2, 12)),
                    "identity-only longcat logits", seeds=IDENTITY_SEEDS,
                    truth_fn=torch_arm(wide, float64))


ERNIE = {**TINY, "num_key_value_heads": 2, "moe_num_experts": 4, "moe_k": 2, "moe_intermediate_size": 32,
         "moe_layer_start_index": 1}
"""A tiny Ernie 4.5 MoE, whose rotary keeps its tables in float32 whatever its input's dtype."""


@pytest.mark.parametrize("family", ["cohere", "ernie4_5_moe"])
def test_a_functional_rotary_computes_the_tables_its_source_rotary_computes(family):
    """A functional rotary (`functional_rotaries`) gives the tables its source rotary gives a call over
    one row, bit for bit and in the same dtype, a narrow input's included: Cohere's in the input's dtype,
    interleaved; Ernie 4.5's in float32 whatever the input, as its rotation reads them."""
    from dew.interop.torchax_fallback import functional_rotaries

    dynamic = {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}
    model = (transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE, rope_parameters=dynamic))
             if family == "cohere" else transformers.Ernie4_5_MoeForCausalLM(
                 transformers.Ernie4_5_MoeConfig(**ERNIE, rope_parameters=dynamic))).eval()
    source = copy.deepcopy(model.model.rotary_emb)
    functional_rotaries(model)
    positions = torch.arange(80)[None]
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.zeros(1, dtype=dtype)
        with torch.no_grad():
            expected, computed = source(x, positions), model.model.rotary_emb(x, positions)
        for theirs, ours in zip(expected, computed, strict=True):
            assert ours.dtype == theirs.dtype
            assert torch.equal(ours, theirs)


MIXTRAL = {**TINY, "num_key_value_heads": 2, "num_local_experts": 4, "num_experts_per_tok": 2,
           "intermediate_size": 32, "tie_word_embeddings": False}
"""A tiny Mixtral, its routed experts dispatched through transformers' experts interface."""


@attending("reference")
def test_experts_the_interface_dispatches_run_through_dews_grouped_dispatch(tmp_path):
    """A Mixtral taken to tier 3, its routed experts asked of transformers' experts interface (`EXPERTS`):
    Dew's grouped dispatch computes every layer's (`_dew_experts`, its ragged products), and its logits over
    drawn ids hold check 1 against transformers' eager experts, its float64 twin the truth."""
    torch.manual_seed(0)
    model = transformers.MixtralForCausalLM(transformers.MixtralConfig(**MIXTRAL)).eval()
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    assert isinstance(loaded, PretrainedFallback)
    forward = jax.jit(loaded.model.apply)
    tokens = token_draw(0x13044, MIXTRAL["vocab_size"], (2, 12))
    # Each layer's experts Dew's grouped products over the rows sorted by expert (`_dew_experts`), which
    # lower to ragged products where transformers' batched products are dense ones: as many a layer as one
    # layer's own Mixtral holds.
    def ragged(directory) -> int:
        held = Pretrained.load(directory, dtype="float32", fallback="torchax")
        program = jax.make_jaxpr(held.model.apply)(held.variables, *tokens(0))
        return sum(eqn.primitive.name.startswith("ragged_dot") for eqn in equations(program))
    single = transformers.MixtralConfig(**{**MIXTRAL, "num_hidden_layers": 1})
    transformers.MixtralForCausalLM(single).save_pretrained(tmp_path / "one")
    one = ragged(tmp_path / "one")
    assert one > 0 and ragged(tmp_path) == MIXTRAL["num_hidden_layers"] * one

    def built(dtype):
        built = transformers.AutoModelForCausalLM.from_config(
            model.config, dtype=dtype, attn_implementation="eager", experts_implementation="eager").eval()
        built.load_state_dict(model.state_dict())
        return built

    with float64():
        wide = built(torch.float64)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_arm(built(torch.float32)), tokens, "interface experts logits", seeds=8,
                    truth_fn=torch_arm(wide, float64))


GEMMA3 = {**TINY, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 4,
          "layer_types": ["sliding_attention", "full_attention"], "intermediate_size": 64}
"""A tiny Gemma 3 text decoder of one sliding and one full layer, whose masks and rotary tables differ by
layer."""


@attending("reference")
@pytest.mark.parametrize(("family", "order", "loop"), [
    ("llama", (0, 0, 0, 1), Loop(steps=3, layers=(0, 1), step_norm=False)),
    ("gemma3_text", (0, 1, 0, 1), Loop(steps=2, layers=(0, 2), step_norm=False)),
], ids=["llama-one-layer", "gemma3-sliding-and-full"])
def test_a_looped_tier_three_source_runs_its_block_as_a_decoder_repeating_its_layers(tmp_path, family, order,
                                                                                     loop):
    """A source taken to tier 3 looping a block of its layers (`TorchCausalLM.loop`, no step norm): its logits
    over drawn ids hold check 1 against transformers' own decoder of those layers repeated in `order`, each
    the source's, its float64 twin the truth; each repeated layer reads its own masks and rotary tables (a
    Gemma 3 block of a sliding and a full layer). A run's configuration sets the loop
    (`DecoderRunConfig.looped`), the source's parameters its own; a count alone over no loop, a loop stating
    an exit gate, and a release of the looped source (whose config records no loop) are refused."""
    config = LLAMA if family == "llama" else GEMMA3
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(
        transformers.AutoConfig.for_model(family, **config)).eval()
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    assert isinstance(loaded, PretrainedFallback)
    # A run's loop (`DecoderRunConfig.looped`): the source's own parameters, none drawn; a run's pass count
    # restates it, and alone, over a source with no loop, is refused.
    from dew.config import DecoderRunConfig

    held = DecoderRunConfig(loop=dataclasses.replace(loop, steps=loop.steps + 1),
                            passes=loop.steps).looped(loaded)
    looped = held.model
    assert looped.loop == loop and held.variables is loaded.variables and not held.fresh
    with pytest.raises(ValueError):
        DecoderRunConfig(passes=2).looped(loaded)
    with pytest.raises(ValueError):
        held.export()
    draw = token_draw(0x13046, config["vocab_size"], (2, 12))
    with pytest.raises(ValueError):
        loaded.model.clone(loop=dataclasses.replace(loop, exit_gate=True)).apply(loaded.variables, *draw(0))
    assert loaded.model.with_passes(loop.steps, loop.layers, exit_gate=True) is None
    forward = jax.jit(looped.apply)
    state = model.state_dict()

    def repeated(dtype):
        stated = {**config, "num_hidden_layers": len(order)}
        if family != "llama":
            stated["layer_types"] = [config["layer_types"][layer] for layer in order]
        built = transformers.AutoModelForCausalLM.from_config(
            transformers.AutoConfig.for_model(family, **stated)).to(dtype).eval()
        weights = {name: value for name, value in state.items() if not name.startswith("model.layers.")}
        for index, layer in enumerate(order):
            prefix = f"model.layers.{layer}."
            weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                        for name, value in state.items() if name.startswith(prefix)}
        built.load_state_dict(weights)
        built.set_attn_implementation("eager")
        return built

    with float64():
        wide = repeated(torch.float64)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_arm(repeated(torch.float32)), draw, f"looped tier 3 {family} logits", seeds=8,
                    truth_fn=torch_arm(wide, float64))


def test_a_looped_source_on_dews_attention_decodes_each_prefix_as_its_repeated_layers_run_it(tmp_path):
    """An unregistered source on Dew's attention (`dew_attention`) looping its first layer (Cohere's, all
    full layers) opens a decode cache whose later pass keeps entries of its own (row 13142), and decodes
    through it: a prompt prefilled whole, then a token a call, each step's logits holding check 1 against
    transformers' decoder of those layers repeated running that prefix whole, its float64 twin's one forward
    the truth; its greedy generation (`TextGeneration`, as a run's preview and a saved run's task draw) is the
    looped forward's argmax at each step. Its loop exits no pass but its last, so a loss weighing each
    pass's exit is refused as it is built, where a native looped decoder's is taken."""
    from test_pass_weights import looped as native_looped

    from dew.inference import TextGeneration
    from dew.objectives.lm import LMObjective
    from dew.sampling import Sampling

    model = saved_cohere(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    assert isinstance(loaded, PretrainedFallback) and loaded.model.graph.dew_attention
    looped = loaded.model.with_loop(Loop(steps=2, layers=(0, 1), step_norm=False))
    with pytest.raises(ValueError):
        LMObjective(dataclasses.replace(loaded, model=looped), SEQ, pass_weights="mean")
    # Weights on the last pass alone are its own loss, which reads no earlier exit.
    LMObjective(dataclasses.replace(loaded, model=looped), SEQ, pass_weights=(0.0, 1.0))
    LMObjective(native_looped(), 16, pass_weights="mean")
    state = model.state_dict()

    def repeated(dtype):
        config = transformers.CohereConfig(**{**COHERE, "num_hidden_layers": 3})
        built = transformers.CohereForCausalLM(config)
        weights = {name: value for name, value in state.items() if not name.startswith("model.layers.")}
        for index, layer in enumerate((0, 0, 1)):
            prefix = f"model.layers.{layer}."
            weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                        for name, value in state.items() if name.startswith(prefix)}
        built.load_state_dict(weights)
        built.set_attn_implementation("eager")
        return built.to(dtype).eval()

    steps, vocab = 4, COHERE["vocab_size"]

    @jax.jit
    def decoded(variables, prompt, continued):
        state = looped.apply(variables, prompt.shape[0], method="init_cache", mutable=["cache"])[1]
        logits, state = looped.apply({**variables, **state}, prompt, decode=True, mutable=["cache"])
        stepped = [logits[:, -1]]
        for step in range(steps):
            logits, state = looped.apply({**variables, **state}, continued[:, step:step + 1], decode=True,
                                         mutable=["cache"])
            stepped.append(logits[:, 0])
        return jnp.stack(stepped, axis=1)

    def draw(seed):
        rng = np.random.default_rng([0x13142, seed])
        return (rng.integers(0, vocab, (2, 6)).astype(np.int32),
                rng.integers(0, vocab, (2, steps)).astype(np.int32))

    def theirs(source, precision=contextlib.nullcontext, *, stepped: bool = True):
        def forward(ids):
            with precision(), torch.no_grad():
                return source(torch.from_numpy(ids).long()).logits.double().numpy()

        def run(prompt, continued):
            ids = np.concatenate([prompt, continued], axis=1)
            if stepped:
                return np.stack([forward(ids[:, :6 + step])[:, -1] for step in range(steps + 1)], axis=1)
            return forward(ids)[:, 5:6 + steps]
        return as_given(run)

    with float64():
        wide = repeated(torch.float64)
    assert_as_exact(as_given(lambda prompt, continued: np.asarray(
        decoded(loaded.variables, prompt, continued), np.float64)), theirs(repeated(torch.float32)), draw,
        "looped tier 3 cached logits", seeds=8, truth_fn=theirs(wide, float64, stepped=False))
    prompt, _ = draw(0)
    task = TextGeneration(looped, loaded.variables, sampling=Sampling(temperature=0.0))
    generated = np.asarray(task(prompt.tolist(), steps, key=0).tokens)
    full = np.asarray(looped.apply(loaded.variables, jnp.asarray(generated)))
    np.testing.assert_array_equal(generated[:, 6:], full[:, 5:-1].argmax(-1))


RECOMPUTED_DROPOUT_SEEDS = 8
"""A recomputed step's dropout gradients against the unrecomputed step's under each seed's key: one
function in two programs, whose errors from float64 pair draw by draw, resolved at the fewest seeds
(`FEWEST_SEEDS`)."""


def test_a_recomputed_layer_that_drops_draws_its_forwards_draws(tmp_path):
    """A source whose layers draw (attention dropout, ATen's, which no public torch function names) trains
    recomputed under a dropout key: each recomputed layer draws from the key its forward handed it, so its
    step's gradients are the unrecomputed step's under the same key, on par from that step in float64,
    whose masks are the same (check 1: two programs, row 13147), and another key draws otherwise.
    Unseeded, training is refused, leaving torchax's key as it was."""
    from dew.interop.torchax_fallback import _environment

    dropping = transformers.LlamaConfig(**{**LLAMA, "attention_dropout": 0.5})
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(dropping).save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    tokens = np.random.default_rng(0x13147).integers(0, LLAMA["vocab_size"], (2, 8)).astype(np.int32)
    env = _environment()
    before = env.prng_key
    recomputed = loaded.model.clone(remat=True)
    with pytest.raises(ValueError):
        jax.make_jaxpr(lambda v: loaded.model.apply(v, tokens, train=True))(loaded.variables)
    assert env.prng_key is before

    @functools.partial(jax.jit, static_argnums=0)
    def gradient(model, variables, seed):
        """The step's gradient in each parameter (its buffers, a rotary table among them, are no
        parameters, and keep their float32 in a float64 model)."""
        def loss(params):
            return jnp.sum(model.apply({**variables, "params": params}, tokens, train=True,
                                       rngs={"dropout": jax.random.key(seed)}))
        return jax.grad(loss)(variables["params"])

    # The recomputed step and the unrecomputed one are two programs of one function where their masks are
    # one: check 1 from the unrecomputed step in float64, whose masks are the float32 run's (`dew.nn.dropout
    # .kept`). A recomputed layer drawing another key's masks would sit a dropout's difference away.
    held = widened(loaded.variables)

    def truth(seed):
        with jax.enable_x64(new_val=True):
            return jax.device_get(gradient(loaded.model, held, seed))

    assert_as_exact(as_given(lambda seed: jax.device_get(gradient(recomputed, loaded.variables, seed))),
                    as_given(lambda seed: jax.device_get(gradient(loaded.model, loaded.variables, seed))),
                    lambda seed: (np.asarray(seed, np.uint32),), "a recomputed step's dropout gradients",
                    seeds=RECOMPUTED_DROPOUT_SEEDS, truth_fn=as_given(truth))
    assert any(not np.array_equal(np.asarray(one), np.asarray(two)) for one, two in zip(
        jax.tree.leaves(gradient(recomputed, loaded.variables, 1)),
        jax.tree.leaves(gradient(recomputed, loaded.variables, 2)), strict=True))


def test_a_trace_held_inside_a_layer_keeps_another_threads_trace_out_until_it_leaves(tmp_path):
    """One tier-3 source traced in two threads at once, a seeded training call (attention dropout) in one
    and a plain evaluation in the other: the first held inside its first decoder layer (a forward pre-hook)
    keeps the second, which has announced its call, from entering any trace until it is released, as one
    trace at a time binds the module's parameters, training mode and seams (`_TRACING`); and each call's
    logits are, bit for bit, what it gives alone (row 13156, the review of row 13139's witness)."""
    import threading

    torch.manual_seed(0)
    config = transformers.LlamaConfig(**{**LLAMA, "attention_dropout": 0.5})
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    model = loaded.model
    (ids,) = token_draw(0x13156, LLAMA["vocab_size"], (2, 12))(0)

    def trained():
        return np.asarray(model.apply(loaded.variables, ids, train=True, rngs={"dropout": jax.random.key(3)}))

    def evaluated():
        return np.asarray(model.apply(loaded.variables, ids))

    alone = {"trained": trained(), "evaluated": evaluated()}
    held, release, announced, entered = (threading.Event() for _ in range(4))
    holder = {}

    def hook(module, args):
        if threading.current_thread() is holder.get("first") and not held.is_set():
            held.set()
            release.wait(timeout=600)
        elif threading.current_thread() is holder.get("second"):
            entered.set()

    layer = model.graph.module._model.get_decoder().layers[0]
    handle = layer.register_forward_pre_hook(hook)
    ran = {}

    def first():
        holder["first"] = threading.current_thread()
        ran["trained"] = trained()

    def second():
        holder["second"] = threading.current_thread()
        held.wait(timeout=600)
        announced.set()
        ran["evaluated"] = evaluated()

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    try:
        for thread in threads:
            thread.start()
        assert held.wait(timeout=600) and announced.wait(timeout=600)
        # Held inside a layer, the first trace keeps the second from reaching any layer while it waits.
        assert not entered.wait(timeout=10)
        release.set()
        for thread in threads:
            thread.join(timeout=600)
    finally:
        release.set()
        handle.remove()
    assert sorted(ran) == ["evaluated", "trained"]
    for name, logits in ran.items():
        np.testing.assert_array_equal(logits, alone[name], err_msg=name)


def test_two_variants_of_one_source_trace_side_by_side_as_each_does_alone(tmp_path):
    """Two variants of one tier-3 source sharing its torch graph (`PretrainedFallback.with_model`'s): a loop
    over its first layer and its layers recomputed, each one's gradient traced (an unjitted call traces) four
    times in a thread of its own, both threads at once. Each gives what it gives alone, bit for bit: a
    trace's layer seam, training mode and parameter binding are its own (row 13139), where a seam installed
    in place on the shared layers wrapped or removed the other trace's."""
    import threading

    torch.manual_seed(0)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA)).save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    variants = (loaded.model.with_loop(Loop(steps=3, layers=(0, 1), step_norm=False)),
                loaded.model.clone(remat=True))
    assert variants[0].graph is variants[1].graph is loaded.model.graph
    (ids,) = token_draw(0x13139, LLAMA["vocab_size"], (2, 12))(0)

    def gradient(model):
        return jax.grad(lambda variables: jnp.sum(model.apply(variables, ids, train=True)))(loaded.variables)

    alone = [gradient(model) for model in variants]
    start, ran = threading.Barrier(len(variants)), {}

    def run(index):
        start.wait()
        ran[index] = [gradient(variants[index]) for _ in range(4)]

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(variants))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(ran) == [0, 1]
    for index, runs in ran.items():
        for each in runs:
            for got, wanted in zip(jax.tree.leaves(each), jax.tree.leaves(alone[index]), strict=True):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(wanted))


def test_a_plain_trace_nested_in_a_looped_ones_seam_runs_its_own_layers_and_leaves_the_mode(tmp_path):
    """A tier-3 source's plain call traced inside another trace's loop seam (`_layer_seam`, its layers' one
    dispatcher shared) runs its layers once, at the first pass, as it does alone, bit for bit: a trace's
    seam is its own even where it runs none (row 13139's review); and a training call leaves the source
    model in the mode it was loaded in (eval), where its wrapper's flag was restored onto it."""
    from dew.interop.torchax_fallback import _environment, _layer_seam

    torch.manual_seed(0)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA)).save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    source = loaded.model.graph.module._model
    (ids,) = token_draw(0x13139, LLAMA["vocab_size"], (2, 12))(1)
    alone = loaded.model.apply(loaded.variables, ids)
    assert not source.training
    loaded.model.apply(loaded.variables, ids, train=True)
    assert not source.training
    with _layer_seam(source, _environment(), layers=None, loop=Loop(steps=3, layers=(0, 1), step_norm=False)):
        nested = loaded.model.apply(loaded.variables, ids)
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(alone))


COUNTED_SEEDS = 8
"""A counted tier 3 loop against the loop of that many passes: one function in two programs, whose errors
from float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


def test_a_looped_tier_3_source_trains_at_a_count_each_microbatch_draws(tmp_path):
    """A source taken to tier 3 looping its first layer three passes runs a count a call gives
    (`loop_passes`): its logits at each count are the loop of that many passes', on par (check 1: two
    programs, from transformers' unrolled Llama in float64), each later pass at or past the count skipped,
    as a native loop's counted pass (`looping.counted_branch`, row 13144); its
    later passes run under one scan, the block traced once, so its program is as long at six passes as at
    three; and a trainer drawing each microbatch's count (`TrainerAdvanced.sampled_passes`) steps it at more
    than one count, every loss finite."""
    from dew.training.compiler import DrawingStep
    from dew.training.interval import Interval
    from dew.training.phase_passes import SampledPasses

    torch.manual_seed(0)
    source = transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA))
    source.save_pretrained(tmp_path)
    tensors = source.state_dict()
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    looped = loaded.model.with_loop(Loop(steps=3, layers=(0, 1), step_norm=False))
    # A row a device of the trainer's data axis (a CPU run's eight).
    draw = token_draw(0x13144, LLAMA["vocab_size"], (8, 12))
    (ids,) = draw(0)
    counted = jax.jit(lambda variables, ids, passes: looped.apply(variables, ids, method="logits",
                                                                  loop_passes=passes))

    def unrolled(count: int):
        """transformers' Llama of the loop at `count` passes, its first layer repeated, in float64."""
        layers = (0,) * count + tuple(range(1, LLAMA["num_hidden_layers"]))
        with float64():
            built = transformers.LlamaForCausalLM(transformers.LlamaConfig(
                **{**LLAMA, "num_hidden_layers": len(layers)}))
            weights = {name: value for name, value in tensors.items() if not name.startswith("model.layers.")}
            for index, layer in enumerate(layers):
                prefix = f"model.layers.{layer}."
                weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                            for name, value in tensors.items() if name.startswith(prefix)}
            built.load_state_dict(weights)
            return built.to(torch.float64).eval()

    # The counted loop and the loop of that many passes are two programs: check 1, from transformers'
    # unrolled Llama in float64.
    for count in (1, 2, 3):
        wide = unrolled(count)

        @as_given
        def truth(ids, wide=wide):
            with float64():
                return torch_logits(wide, ids)

        assert_as_exact(lambda ids, count=count: counted(loaded.variables, ids, jnp.int32(count)),
                        dew_path(lambda ids, count=count: looped.with_passes(count).apply(loaded.variables,
                                                                                          ids)),
                        draw, f"a tier 3 loop counted at {count} passes", seeds=COUNTED_SEEDS, truth_fn=truth)
    # The block traced once under the passes' scan, whatever their count: one program as long at 3 as at 6.
    def equations_at(steps):
        model = looped.with_passes(steps)
        return len(jax.make_jaxpr(lambda variables: model.apply(variables, ids))(loaded.variables).jaxpr.eqns)

    assert equations_at(3) == equations_at(6)
    held = dataclasses.replace(loaded, model=looped)
    trainer = Trainer(LMObjective(held, 11, ema_decay=None), optax.sgd(0.1), key=jax.random.key(0),
                      advanced=TrainerAdvanced(sampled_passes=SampledPasses(mean=2.0, dispersion=0.5, cap=3)))
    state, _, _ = trainer.place()
    batch = {"text": jnp.asarray(ids)}
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    counts, interval = [], Interval(0.0, None, microbatches=0)
    for index in range(6):
        step.drawn(interval, index)
        counts.extend(step.counts)
        state, loss, *_ = step(state, batch)
        assert np.isfinite(float(loss)), (index, counts)
    assert len(set(counts)) > 1, counts
