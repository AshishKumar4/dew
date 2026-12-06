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
from reference_error import as_given, assert_as_exact, dew_path, torch_with_gradients, widened, with_gradients

from _dew_torch.precision import float64, float64_twin
from dew.data.dataset import Loader
from dew.distributed.placement import Layout
from dew.interop import Pretrained
from dew.interop.pretrained import PretrainedFallback
from dew.interop.torchax_fallback import TorchCausalLM, TransformersTierWarning
from dew.nn.backbones.decoder_stack import Loop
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


QWEN3_NEXT = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 16, "intermediate_size": 96, "vocab_size": 256, "max_position_embeddings": 64,
              "tie_word_embeddings": False, "pad_token_id": 0, "linear_num_key_heads": 2,
              "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 8,
              "linear_conv_kernel_dim": 4, "layer_types": ["linear_attention", "full_attention"],
              "mlp_only_layers": [0, 1], "partial_rotary_factor": 0.5}
"""A dense hybrid Qwen3-Next: a gated delta net beside a full attention layer, each with an RMSNorm pair
and a gated MLP."""


QUALIFIED_SEEDS = 64
"""The qualified source's check-1 seeds."""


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


DROPPING_SEEDS = 8
"""The dropping call's check-1 seeds, sized by `seeds_for` on armada."""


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


def tied_float32(tmp_path):
    """Llama's tied head stored and computing in float32, as `TorchTableLM` loads it."""
    head_model("tied").save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        loaded = Pretrained.load(tmp_path, fallback="torchax", dtype="float32")
    assert type(loaded.model).__name__ == "TorchTableLM"
    return loaded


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


IDENTITY_SEEDS = 8
"""The identity-only Longcat's declared check-1 seeds, sized by `seeds_for` on armada."""


ERNIE = {**TINY, "num_key_value_heads": 2, "moe_num_experts": 4, "moe_k": 2, "moe_intermediate_size": 32,
         "moe_layer_start_index": 1}
"""A tiny Ernie 4.5 MoE, whose rotary keeps its tables in float32 whatever its input's dtype."""


MIXTRAL = {**TINY, "num_key_value_heads": 2, "num_local_experts": 4, "num_experts_per_tok": 2,
           "intermediate_size": 32, "tie_word_embeddings": False}
"""A tiny Mixtral, its routed experts dispatched through transformers' experts interface."""


GEMMA3 = {**TINY, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 4,
          "layer_types": ["sliding_attention", "full_attention"], "intermediate_size": 64}
"""A tiny Gemma 3 text decoder of one sliding and one full layer, whose masks and rotary tables differ by
layer."""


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


def test_a_run_removing_a_tier_3_sources_loop_runs_the_source_it_was_loaded_as(tmp_path):
    """A run removing its start's loop (`dew.config.REMOVED`, `_unlooped`) from a looped tier-3 source runs
    its stack once, every weight as loaded, its logits the unlooped source's bit for bit: a tier-3 loop
    declares no parameter of its own (`runnable_loop`), and the source drops none."""
    from dew.config import _unlooped

    torch.manual_seed(0)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA)).save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    looped = dataclasses.replace(loaded, model=loaded.model.with_loop(Loop(steps=3, layers=(0, 1),
                                                                         step_norm=False)))
    unlooped = _unlooped(looped)
    (ids,) = token_draw(0x15375, LLAMA["vocab_size"], (2, 12))(0)
    assert unlooped.model.loop is None
    assert jax.tree.structure(unlooped.variables) == jax.tree.structure(loaded.variables)
    np.testing.assert_array_equal(unlooped.model.apply(unlooped.variables, ids),
                                  loaded.model.apply(loaded.variables, ids))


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
