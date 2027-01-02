"""LoRA's rsLoRA scaling and its branch dropout in training against PEFT's
own forward, backward and SGD steps over drawn token ids, factors and
masks (`tools/lora_peft_reference.py`'s runs), and a target that contracts
and produces several axes against a float64 oracle of its forward and its
factors' gradient."""

import contextlib
import dataclasses
import functools
import json
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
from flax import linen as nn
from model_support import attending
from peft import LoraConfig, inject_adapter_in_model
from reference_error import (
    GateFailure,
    as_given,
    assert_as_exact,
    assert_as_exact_over_orders,
    assert_fp32_reduction_bound,
    with_gradients,
)
from safetensors.numpy import load_file, save_file
from tool_support import run_from

from dew import lora
from dew.batch import FROZEN, leaves_by_path, merge, thaw
from dew.interop.pretrained import Pretrained
from dew.interop.safetensors_io import read_file
from dew.lora import Adapter, LoRA, Target
from dew.nn.backbones.layer_names import Deferred
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import Optax, OptimConfig
from dew.registry import from_record, to_record

ROOT = Path(__file__).resolve().parents[1]
LLAMA = ROOT / "tests" / "fixtures" / "hf" / "llama-tiny"
FIXTURES = ROOT / "tests" / "fixtures" / "lora_peft"


STEP = Step(step=jnp.int32(0), key=jax.random.key(1), ema=None)
"""The training step whose loss the fixtures' gradients are, and whose draw `dew_masks` wrote
masks.npz from."""


@functools.cache
def peft_reference():
    """tools/lora_peft_reference.py, PEFT's runs and the draws of Dew's branch dropout, loaded as a script
    from its directory."""
    with run_from("lora_peft_reference", "tools") as module:
        return module


@functools.cache
def adapted(case: str):
    """The case's PEFT adapter on the tiny Llama, read by `LoRA.load`, and its reference arrays."""
    with np.load(FIXTURES / case / "reference.npz") as data:
        reference = {key: data[key] for key in data}
    decoder = Pretrained.load(LLAMA, dtype="float32")
    return LoRA.load(decoder.model, decoder.variables, FIXTURES / case / "adapter",
                     layouts=decoder.layouts), reference


PEFT_SEEDS = {"rslora": 512, "dropout": 256}
"""Each case's declared seeds, sized by `seeds_for` paired (armada, 11-06; rslora's again 12-14, its 64 left
its training step's verdict inconclusive on a fleet host)."""


@functools.cache
def trainer(case: str):
    """The case's adapter in the LM objective over the fixture's token shape, its initialized tree, and
    one training step's logits, gradient in every factor and the factors after two steps of SGD at PEFT's
    run's rate (tools/lora_peft_reference.py's `SGD`), each branch's dropout given its mask (`given`),
    compiled."""
    rate = peft_reference().SGD["lr"]
    adapter, reference = adapted(case)
    objective = LMObjective(adapter.model, reference["input_ids"].shape[1] - 1, variables=adapter.variables,
                            ema_decay=None)
    params = nn.unbox(objective.init(jax.random.key(0)))
    sgd = OptimConfig(optimizer=Optax('optax:sgd'), lr=rate, clip=0.0).build(2)

    @jax.jit
    def run(tokens, factors, masks):
        def loss(moving):
            with given(adapter, masks):
                stats, _ = objective.loss({**params, "params": moving}, {"text": tokens}, STEP)
            return objective.reduce_loss(stats)[0]

        moving, state = factors, sgd.init(factors)
        for _ in range(2):
            updates, state = sgd.update(jax.grad(loss)(moving), state, moving)
            moving = optax.apply_updates(moving, updates)
        logits = adapter.model.apply(merge(adapter.variables, {"params": factors}), tokens)
        return logits, jax.grad(loss)(factors), moving

    return adapter, objective, params, run


def drawn(case: str):
    """The case's draw: a seed's token ids of the fixture's shape; its adapter's factors as PEFT draws an
    A, uniform within one over the root of its fan-in, and each B normal at 0.2, the fixture's own scale,
    so the adapter moves the logits, in Dew's layout and exported in PEFT's (`peft_factors`); and where
    the adapter drops its branch inputs, each target's keep mask by PEFT module path, kept at 1 - p."""
    adapter, _, params, _ = trainer(case)
    shape = adapted(case)[1]["input_ids"].shape
    vocabulary = json.loads((LLAMA / "config.json").read_text())["vocab_size"]
    with np.load(FIXTURES / "dropout" / "masks.npz") as saved:
        shapes = {name: saved[name].shape for name in saved.files}

    def draw(seed):
        rng = np.random.default_rng([2126, seed])
        tokens = rng.integers(0, vocabulary, shape, dtype=np.int32)

        def factor(path, leaf):
            if path[-1].key == "lora_A":
                bound = 1 / np.sqrt(np.prod(leaf.shape[:-1]))
                return rng.uniform(-bound, bound, leaf.shape).astype(np.float32)
            return (rng.normal(size=leaf.shape) * 0.2).astype(np.float32)

        factors = jax.tree_util.tree_map_with_path(factor, params["params"])
        with tempfile.TemporaryDirectory() as directory:
            peft = {name: value.astype(np.float32)
                    for name, value in peft_factors(adapter, factors, Path(directory)).items()}
        masks = (None if not adapter.dropout else
                 {name: rng.random(size) >= adapter.dropout for name, size in shapes.items()})
        return tokens, factors, peft, masks
    return draw


def trained(case: str):
    """Dew's arm: one training step's gradient in every factor and every factor after two SGD steps, as a
    run builds its optimizer (`OptimConfig`), the factors exported in PEFT's layout (`Adapter.save`):
    what a user trains, not each step's move; and where the adapter drops no branch input, its logits,
    which PEFT's training forward gives under its masks where it does (`adapted_logits`)."""
    adapter, _, _, run = trainer(case)

    @as_given
    def arm(tokens, factors, peft, masks):
        logits, gradient, moving = run(tokens, factors, masks)
        with tempfile.TemporaryDirectory() as directory:
            exported = peft_factors(adapter, gradient, Path(directory) / "gradient")
            stepped = peft_factors(adapter, moving, Path(directory) / "stepped")
        return {**adapted_logits(adapter, logits), "gradient": exported, "trained": stepped}
    return arm


def adapted_logits(adapter, logits) -> dict:
    """The logits leaf of an arm whose adapter drops no branch input: PEFT's run gives the logits of its
    training forward, which drops a branch's inputs where the adapter does, and Dew's are its forward's."""
    return {} if adapter.dropout else {"logits": logits}


def peft_trained(case: str):
    """PEFT's arm and its float64 truth: the case's adapter on the tiny Llama (`peft_model`) given the
    draw's factors through PEFT's own state loading, run as `trained` is, in the draw's precision
    (`tools/lora_peft_reference.py`'s `run`, its float64 twin `widened`)."""
    from peft import set_peft_model_state_dict

    model = peft_model(case)

    @as_given
    def arm(tokens, factors, peft, masks):
        dtype = torch.float64 if next(iter(peft.values())).dtype == np.float64 else torch.float32
        loaded = set_peft_model_state_dict(model, {lora.PEFT_PREFIX + name: torch.as_tensor(np.float32(value))
                                                   for name, value in peft.items()})
        assert not loaded.unexpected_keys, loaded.unexpected_keys
        ran = peft_reference().run(model, torch.as_tensor(tokens).long(), dtype, masks,
                                   adapted(case)[0].dropout)
        tail = "_f64" if dtype == torch.float64 else ""
        return {**adapted_logits(adapted(case)[0], ran[f"adapted_logits{tail}"]),
                "gradient": {name: ran[f"grad/{name}{tail}"] for name in peft},
                "trained": {name: ran[f"stepped/{name}{tail}"] for name in peft}}
    return arm


@functools.cache
def peft_model(case: str):
    """PEFT's model of the case's adapter on the tiny Llama, trainable."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(LLAMA, dtype=torch.float32)
    return PeftModel.from_pretrained(base, FIXTURES / case / "adapter", is_trainable=True)


def assert_trains_as_peft(case: str):
    """One training step's gradient in all twelve factors, every factor after two SGD steps,
    the factors exported in PEFT's layout, and an adapter without dropout's logits, as exact as PEFT's
    float32 run against its float64 run over drawn token ids, factors and masks (check 1); and the loss,
    one number, held on the fixture's own adapter over the case's residual orders
    (`assert_loss_over_orders`)."""
    adapter, reference = adapted(case)
    assert len(drawn(case)(0)[2]) == 12
    reference_arm = peft_trained(case)
    assert_as_exact(trained(case), reference_arm, drawn(case), f"one {case} training step",
                    seeds=PEFT_SEEDS[case], truth_fn=reference_arm)
    masks = None
    if adapter.dropout:
        with np.load(FIXTURES / case / "masks.npz") as saved:
            masks = {name: saved[name] for name in saved.files}
    _, objective, params, _ = trainer(case)
    assert_loss_over_orders(adapter, objective, params, reference, case, masks)


def assert_loss_over_orders(adapter, objective, params, reference, case: str, masks) -> None:
    """The training loss over the case's residual orders (`orders.npz`, tools/lora_peft_reference.py's
    `in_order`), its distance from PEFT's float64 loss, which no order moves, as exact as PEFT's
    float32 run's over the same orders (`assert_as_exact_over_orders`): one loss against one is a
    single rounding draw against another, and a draw of PEFT's sits a few ulps from float64 or far
    nearer by chance. Order 0, the identity, computes the loss the plain run does."""
    adapter_orders, in_order = peft_reference().adapter_orders, peft_reference().in_order
    with np.load(FIXTURES / case / "orders.npz") as recorded:
        drawn, theirs = recorded["orders"], recorded["loss"]
    whole, residual_inputs = adapter_orders(adapter)
    tokens = jnp.asarray(reference["input_ids"])

    def loss(variables, masks):
        with given(adapter, masks):
            stats, _ = objective.loss({**params, **variables}, {"text": tokens}, STEP)
        return objective.reduce_loss(stats)[0]

    mine = []
    for order in drawn:
        variables, moved = in_order(adapter, whole, residual_inputs, np.asarray(order, np.int64), masks)
        mine.append(abs(np.float64(loss(variables, moved)) - np.float64(reference["loss_f64"])))
    assert mine[0] == abs(np.float64(loss(adapter.variables, masks)) - np.float64(reference["loss_f64"]))
    assert_as_exact_over_orders(np.asarray(mine), theirs, "the loss")


@contextlib.contextmanager
def given(adapter, masks: dict[str, np.ndarray] | None):
    """Each target's branch dropout given its mask in `masks`, by PEFT module path
    (`branch_dropout`), keeping its input where the mask does at 1 / (1 - p) of the rate the
    branch drops at, as torch's dropout keeps it; no change where `masks` is None."""
    branch_dropout = peft_reference().branch_dropout

    def dropped(next_fun, args, kwargs, context):
        owner = branch_dropout(adapter, context)
        if owner is None:
            return next_fun(*args, **kwargs)
        return jnp.where(masks[owner], args[0] / (1 - context.module.rate), 0)

    if masks is None:
        yield
        return
    with nn.intercept_methods(dropped):
        yield


def peft_factors(adapter, factors, directory) -> dict[str, np.ndarray]:
    """The tree `factors`, shaped as the adapter's own, exported in PEFT's layout (`Adapter.save`)
    and read back, by PEFT's module path, as float64."""
    adapter.save(merge(adapter.variables, {"params": factors}), directory)
    return {key.removeprefix(lora.PEFT_PREFIX): np.asarray(value, np.float64)
            for key, value in load_file(directory / lora.PEFT_WEIGHTS).items()}


@attending("reference")
def test_an_rslora_adapter_loads_trains_and_exports_as_peft_trains_it():
    """rsLoRA: each target scales by its own alpha over the square root of its
    own rank (layer 1's v_proj at rank 2, down_proj at alpha 3). The adapted
    logits, and one training step, are PEFT's (`assert_trains_as_peft`)."""
    adapter, _ = adapted("rslora")
    assert (adapter.rslora, adapter.dropout) == (True, 0.0)
    assert_trains_as_peft("rslora")


@attending("reference")
def test_a_dropout_adapter_trains_as_peft_trains_it_on_the_masks_peft_ran_on():
    """Dropout at 0.25: a training step drops each target's branch input,
    `B A dropout(x)`, and not the base path. Each branch's dropout given the
    mask PEFT's run is given, keeping its input where the mask does at
    1 / (1 - p) of the rate the branch drops at, as torch's dropout keeps it
    (`given`), the step's gradients and the factors two steps train are
    PEFT's (`assert_trains_as_peft`), and every target's branch drops."""
    adapter, reference = adapted("dropout")
    assert (adapter.rslora, adapter.dropout) == (False, 0.25)
    with np.load(FIXTURES / "dropout" / peft_reference().MASKS) as saved:
        masks = {name: saved[name] for name in saved.files}
    drawn_by = peft_reference().branch_draws(adapter, reference["input_ids"], STEP)
    assert sorted(masks) == sorted(drawn_by) and len(masks) == 6
    assert_trains_as_peft("dropout")


class Host(nn.Module):
    """One DenseGeneral that contracts the input's last two axes, listed out
    of order, into a (5, 6) output."""

    @nn.compact
    def __call__(self, x):
        return nn.DenseGeneral((5, 6), axis=(-1, -2), name="proj")(x)


class Flattened(torch.nn.Module):
    """`Host`'s target as PEFT adapts it: one Linear of its flattened (48, 30) kernel, `proj`."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(48, 30)

    def forward(self, x):
        return self.proj(x)


MULTI_AXIS_SEEDS = 16
"""Check 1's declared seeds for the multi-axis branch, sized by `seeds_for` (2026-10-21, on armada)."""


@attending("reference")
def test_a_multi_axis_target_steps_as_its_flattened_matrix_does():
    """The branch of a target contracting (8, 6) input axes into (5, 6)
    output ones is the matrix LoRA of the flattened kernel: with x as
    [batch, 48] in the kernel's sorted axis order, A as [48, r] and B as
    [r, 30], the output is x K + bias + s x A B, and a fixed cotangent G
    gives A's gradient s x^T G B^T and B's s (x A)^T G. The float64 truth
    computes that flattened form; PEFT's LoRA of that Linear in torch, float32,
    is the reference Dew's forward and gradients are on par with (check 1),
    over drawn inputs, weights, factors and cotangents. The branch at twice
    its scale fails the site."""
    model = Host()
    target = Target(rank=4, alpha=3.0)
    # One compiled initializer: run op by op, it compiled each primitive apart.
    init = jax.jit(model.init)

    def draw(seed):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(16, 6, 8)).astype(np.float32)
        drawn = nn.unbox(init(jax.random.key(seed), jnp.asarray(x)))
        params = jax.tree.map(np.asarray, drawn)["params"]["proj"]
        return (x, params["kernel"], params["bias"], rng.normal(size=(6, 8, 4)).astype(np.float32),
                rng.normal(size=(4, 5, 6)).astype(np.float32), rng.normal(size=(16, 5, 6)).astype(np.float32))

    _, kernel, bias, a, b, _ = draw(3)
    tree = {"params": {"proj": {"kernel": kernel, "bias": bias, "lora_A": a, "lora_B": b}}}
    adapter = Adapter.bound(model, tree, {("params", "proj"): target}, rslora=False, dropout=0.0, layouts={})
    assert tree["params"]["proj"]["kernel"].shape == (6, 8, 5, 6)
    scale = adapter.scale(target)

    def adapted(adapter: Adapter):
        @jax.jit
        def dew(x, kernel, bias, a, b, cotangent):
            def output(factors):
                node = {"kernel": kernel, "bias": bias, **factors}
                return adapter.model.apply({"params": {"proj": node}}, x)

            forward, gradient = with_gradients(output)({"lora_A": a, "lora_B": b}, cotangent)
            return {"the output": forward, "lora_A's gradient": gradient["lora_A"],
                    "lora_B's gradient": gradient["lora_B"]}
        return dew

    @as_given
    def peft(x, kernel, bias, a, b, cotangent):
        dtype = torch.float64 if x.dtype == np.float64 else torch.float32
        config = LoraConfig(r=target.rank, lora_alpha=target.alpha, target_modules=["proj"])
        layer = inject_adapter_in_model(config, Flattened()).to(dtype).get_submodule("proj")
        weights = dict(layer.named_parameters())
        with torch.no_grad():
            weights["base_layer.weight"].copy_(torch.tensor(kernel.reshape(48, 30).T))
            weights["base_layer.bias"].copy_(torch.tensor(bias.reshape(30)))
            weights["lora_A.default.weight"].copy_(torch.tensor(a.reshape(48, 4).T))
            weights["lora_B.default.weight"].copy_(torch.tensor(b.reshape(4, 30).T))
        out = layer(torch.tensor(x.reshape(16, 48)))
        out.backward(torch.tensor(cotangent.reshape(16, 30)))
        return {"the output": out.detach().numpy().reshape(16, 5, 6),
                "lora_A's gradient": weights["lora_A.default.weight"].grad.numpy().T.reshape(6, 8, 4),
                "lora_B's gradient": weights["lora_B.default.weight"].grad.numpy().T.reshape(4, 5, 6)}

    @as_given
    def flattened(x, kernel, bias, a, b, cotangent):
        dtype = x.dtype.type
        rows, seed = x.reshape(16, 48), cotangent.reshape(16, 30)
        down, up = a.reshape(48, 4), b.reshape(4, 30)
        s = dtype(scale)
        out = rows @ kernel.reshape(48, 30) + bias.reshape(30) + s * ((rows @ down) @ up)
        return {"the output": out.reshape(16, 5, 6),
                "lora_A's gradient": (s * (rows.T @ (seed @ up.T))).reshape(6, 8, 4),
                "lora_B's gradient": (s * ((rows @ down).T @ seed)).reshape(4, 5, 6)}

    assert_as_exact(adapted(adapter), peft, draw, "multi-axis LoRA", seeds=MULTI_AXIS_SEEDS,
                    truth_fn=flattened)
    doubled = Target(rank=4, alpha=6.0)
    faulted = Adapter.bound(model, tree, {("params", "proj"): doubled}, rslora=False, dropout=0.0, layouts={})
    with pytest.raises(GateFailure):
        assert_as_exact(adapted(faulted), peft, draw, "multi-axis LoRA at twice its scale",
                        seeds=MULTI_AXIS_SEEDS, truth_fn=flattened)


MIXTRAL = ROOT / "tests" / "fixtures" / "hf" / "mixtral-tiny"


def _joined_inputs(layouts):
    """`layouts` with each expert's gate and up matrices (`w1`, `w3`) one tensor of the file, `wi`, side by
    side as a source packing the pair writes them: one tensor of an expert built of two banks."""
    joined = {name: layout for name, layout in layouts.items() if not name.endswith((".w1", ".w3"))}
    for name, gate in layouts.items():
        if name.endswith(".w1"):
            up, stem = layouts[name.removesuffix("w1") + "w3"], name.removesuffix("w1") + "wi"
            joined[stem] = dataclasses.replace(gate, name=stem + ".weight", paths=(*gate.paths, *up.paths),
                                               shape=(2 * gate.shape[0], gate.shape[1]), concatenate=1)
    return joined


def _leaf(tree, path):
    return np.asarray(functools.reduce(lambda node, key: node[key], path, tree))


@attending("reference")
@pytest.mark.parametrize("tensor, module", [("w1", "w2"), ("wi", "experts.3.w2")])
def test_an_adapter_training_one_expert_of_a_bank_whole_moves_that_expert_alone_and_saves_it(
        tmp_path, tensor, module):
    """An adapter that trains one expert of a Mixtral source's banks whole (`LoRA.trained` naming
    `...experts.3.w1`, which its checkpoint writes apart, `WeightLayout.expert_index`; or `wi`, one tensor
    of the expert's gate and up matrices): each bank stays frozen, as stored, and the expert trains as a
    leaf of its own (`lora.KEPT_EXPERTS`), a float32 master beside a bfloat16 bank, so a gradient step moves
    its matrices alone, every other expert of its banks as it was (row 19306: the bank trained whole while a
    save wrote the expert alone). Merged, a bank holds the trained expert at its row in the bank's dtype, and
    a save writes that same matrix off the expert's own leaf, building no bank (row 19323); loaded, it
    computes what it computed. Low-rank factors beside it, of every expert's down matrix or of expert 3's
    alone (`LoRA.modules` naming `experts.3.w2`), train and save those experts' alone too (one expert's name
    trained every expert's factors, of which the save wrote its own)."""
    decoder = Pretrained.load(MIXTRAL, dtype="float32", param_dtype="bfloat16")
    layouts = decoder.layouts if tensor == "w1" else _joined_inputs(decoder.layouts)
    tokens = np.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]
    spec = LoRA(rank=2, modules=(module,), trained=(f"layers.0.block_sparse_moe.experts.3.{tensor}",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=layouts)
    ((name, layout),) = adapter.trained.items()
    record = lora.installed_adapter(adapter.model)
    assert from_record(lora.AdapterRecord, to_record(record, lora.AdapterRecord)) == record
    variables = {**adapter.variables, "params": jax.tree.map(lambda leaf: leaf.astype(jnp.float32),
                                                             adapter.variables["params"])}

    @jax.jit
    def loss(params):
        return jnp.sum(jnp.square(adapter.model.apply({**variables, "params": params}, tokens)))

    stepped = {**variables, "params": jax.tree.map(lambda leaf, step: leaf - 0.01 * step, variables["params"],
                                                   jax.grad(loss)(variables["params"]))}
    before, after = (adapter.merge(tree) for tree in (variables, stepped))
    for path in layout.paths:
        frozen, moved = _leaf(before, path), _leaf(after, path)
        assert moved.dtype == jnp.bfloat16 and not np.array_equal(moved[3], frozen[3])
        np.testing.assert_array_equal(np.delete(moved, 3, axis=0), np.delete(frozen, 3, axis=0))
    down = ("params", "layers_0", "mlp", "experts", "down_proj", "kernel")
    same = [np.array_equal(moved, held) for moved, held in zip(_leaf(after, down), _leaf(before, down),
                                                               strict=True)]
    assert not same[3] and all(same[:3]) == (module != "w2"), same

    built: list[tuple] = []

    def held(path, leaf):
        keys = tuple(getattr(key, "key", None) for key in path)
        if ("params", *keys) not in layout.paths:
            return leaf
        return Deferred(leaf.shape, leaf.dtype, lambda: built.append(keys) or leaf)

    adapter.save({**stepped, FROZEN: jax.tree_util.tree_map_with_path(held, stepped[FROZEN])}, tmp_path)
    assert not built
    written = read_file(tmp_path / lora.PEFT_WEIGHTS)[0][lora.PEFT_PREFIX + name]
    whole = np.concatenate([_leaf(after, path)[3].T for path in layout.paths])
    assert written.dtype == whole.dtype
    np.testing.assert_array_equal(written, whole)
    loaded = LoRA.load(decoder.model, decoder.variables, tmp_path, layouts=layouts)
    apply = jax.jit(adapter.model.apply)
    np.testing.assert_array_equal(apply(loaded.variables, tokens), apply(stepped, tokens))


def _mixture(layers: int, experts: int, width: int, hidden: int):
    """A bfloat16 decoder of `layers` mixtures of `experts`, its variables, and the layouts of a source that
    writes each expert's gate, up and down matrices apart, beside its head's."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture

    model = CausalTransformer(vocab_size=64, emb_features=width, num_layers=layers, num_heads=4,
                              mlp_features=hidden, max_seq_len=64, dtype=jnp.bfloat16, tie_embeddings=False,
                              mixture=Mixture(experts=experts, top_k=2))
    drawn = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.zeros((1, 2), jnp.int32)))
    variables = {**drawn, "params": jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), drawn["params"])}
    layouts = {f"layers.{layer}.experts.{expert}.{name}": lora.WeightLayout(
        f"layers.{layer}.experts.{expert}.{name}.weight",
        (("params", f"layers_{layer}", "mlp", "experts", name, "kernel"),), shape, (1, 0),
        expert_index=expert)
        for layer in range(layers) for expert in range(experts)
        for name, shape in (("gate_proj", (hidden, width)), ("up_proj", (hidden, width)),
                            ("down_proj", (width, hidden)))}
    layouts["lm_head"] = lora.WeightLayout("lm_head.weight", (("params", "lm_head", "kernel"),), (64, width),
                                           (1, 0))
    return model, variables, layouts


@attending("reference")
@pytest.mark.parametrize("case", ["dropout", "current", "delayed"])
def test_a_trained_expert_trains_as_a_bank_holding_it_does(case):
    """An adapter training one expert's gate whole in each of two layers beside every expert's low-rank down
    update, against the adapter of the update alone over banks holding that expert, the frozen expert's own
    gate far larger than any other's: the logits and every gradient the two share are the same bits in
    bfloat16, the first layer's through the second's input cotangent. Under dropout, each routed row drops
    the same units; under NVFP4 (`current`), every tensor scale is that of the bank holding the trained
    expert, none the frozen one's; and with `delayed` scales each projection records the same largest
    magnitude (runs of the trained expert's rows apart from the bank's drew, scaled, recorded and rounded
    each of these anew)."""
    from dew.nn.dense import NVFP4_AMAX
    from dew.nn.kernels import generation
    from dew.nn.numerics import DTYPE_PRESETS, DelayedScaling, LowPrecision, Numerics

    recipe = None if case == "dropout" else LowPrecision(
        recipe="nvfp4", roles=("experts",), delayed=DelayedScaling() if case == "delayed" else None)
    rng = np.random.default_rng(3)
    tokens = jnp.asarray(rng.integers(0, 64, (2, 16)), jnp.int32)
    gates = [(f"layers_{layer}", "mlp", "experts", "gate_proj") for layer in range(2)]
    with generation.run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=recipe)):
        model, drawn, layouts = _mixture(2, 4, 128, 128)
        variables = {name: tree for name, tree in drawn.items() if name != NVFP4_AMAX}
        frozen = variables
        for gate in gates:
            bank = jnp.asarray(_leaf(variables, ("params", *gate, "kernel")))
            frozen = merge(frozen, _nested(("params", *gate, "kernel"), bank.at[3].multiply(32)))

        spec = LoRA(rank=2, modules=("down_proj",), dropout=0.5 if case == "dropout" else 0.0)
        plain = spec.apply(model, variables, key=0, layouts=layouts)
        kept = dataclasses.replace(spec, trained=("experts.3.gate_proj",)).apply(
            model, frozen, key=0, layouts=layouts)
        factors = jax.tree.map(lambda leaf: leaf + rng.normal(0.0, 0.1, leaf.shape).astype(leaf.dtype),
                               plain.variables["params"])
        trained = factors
        for gate in gates:
            own = jnp.asarray(_leaf(variables, ("params", *gate, "kernel")))[3:]
            trained = merge(trained, _nested((*gate, lora.KEPT_EXPERTS), own))

        def run(adapter, params):
            def loss(params):
                logits, recorded = adapter.model.apply(
                    {**adapter.variables, "params": params}, tokens, mutable=[NVFP4_AMAX],
                    rngs={"dropout": jax.random.key(1)})
                return jnp.sum(jnp.sin(logits)), (logits, recorded)

            (_, (logits, recorded)), learned = jax.value_and_grad(loss, has_aux=True)(params)
            return logits, recorded, leaves_by_path(learned)

        (logits, recorded, learned), (held, banked, wanted) = run(kept, trained), run(plain, factors)
    np.testing.assert_array_equal(logits, held)
    assert bool(jax.tree.leaves(recorded)) == (case == "delayed")
    jax.tree.map(np.testing.assert_array_equal, recorded, banked)
    for path, want in wanted.items():
        np.testing.assert_array_equal(learned[path], want, "/".join(path))
    assert all(np.any(np.asarray(learned[(*gate, lora.KEPT_EXPERTS)])) for gate in gates)


def _nested(path, leaf) -> dict:
    return functools.reduce(lambda tree, key: {key: tree}, reversed(path), leaf)


@attending("reference")
@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", [{"expert": 4}, {"fsdp": 4}], ids=["expert", "fsdp"])
def test_trained_experts_on_an_expert_mesh_compute_and_learn_as_their_merged_banks_do(axes):
    """Experts an adapter trains whole, run by an exchange over four devices of one expert each, over the
    expert axis or fsdp alone, whichever the rules split them over (`expert_routes.expert_axes`, rows 16442,
    16509): its training step's logits, and a draw's, where each device multiplies the rows routed to the
    trained experts it owns by their own matrices, are on par with the merged banks' on that mesh, and each
    trained expert's gradient, summed over the devices and the exchange's rounds, with its row of the merged
    bank's (check 1 against float64). The adapted and merged programs are two dot graphs, whose float64 sums
    a host may order apart and round to float32 apart at a tie (an AMD runner's step parted from the merged
    one's at one token, row 19459): no bitwise repeat is promised between two implementations
    (docs/design/testing.md)."""
    from dew.nn.moe import inference_exchanges
    from dew.training import MeshSpec

    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    spec = LoRA(rank=2, modules=("w2",), trained=("experts.3.w1", "experts.1.w1"))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    gates = [(layer, "mlp", "experts", "gate_proj") for layer in ("layers_0", "layers_1")]
    mesh = MeshSpec(**axes).build(jax.devices()[:4])
    held = jnp.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]

    def draw(seed):
        rng = np.random.default_rng([31, seed])
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf + rng.normal(0.0, 0.1, leaf.shape).astype(leaf.dtype)
            if path[-1].key == lora.KEPT_EXPERTS else leaf, adapter.variables["params"])
        variables = {**adapter.variables, "params": params}
        return variables, adapter.merge(variables), rng.integers(0, 32, held.shape).astype(np.int32)

    def stepped(model):
        def loss(params, rest, tokens):
            logits = model.apply({**rest, "params": params}, tokens)
            return jnp.sum(jnp.sin(logits)), logits

        return jax.jit(jax.value_and_grad(loss, has_aux=True))

    adapted, merged, wide = (stepped(model) for model in (
        adapter.model, decoder.model, decoder.model.clone(dtype=jnp.float64)))
    drawn_adapted, drawn_merged = jax.jit(adapter.model.apply), jax.jit(decoder.model.apply)

    def banked(run, variables, tokens):
        """The step's logits and the gradients of the trained experts, their rows of the merged banks'."""
        (_, logits), learned = run(variables["params"], {}, tokens)
        return {"logits": np.asarray(logits),
                **{gate[0]: _leaf(learned, (*gate, "kernel"))[[1, 3]] for gate in gates}}

    def dew(variables, whole, tokens):
        rest = {name: tree for name, tree in variables.items() if name != "params"}
        with jax.set_mesh(mesh):
            (_, logits), learned = adapted(variables["params"], rest, tokens)
            with inference_exchanges():
                drawn = drawn_adapted(variables, tokens)
        return {"logits": np.asarray(logits), "drawn": np.asarray(drawn),
                **{gate[0]: _leaf(learned, (*gate, lora.KEPT_EXPERTS)) for gate in gates}}

    def reference(variables, whole, tokens):
        with jax.set_mesh(mesh):
            stepped_whole = banked(merged, whole, tokens)
            with inference_exchanges():
                drawn = drawn_merged(whole, tokens)
        return {**stepped_whole, "drawn": np.asarray(drawn)}

    def truth(variables, whole, tokens):
        # A draw's logits are its forward's, the float64 step's.
        with jax.enable_x64(new_val=True):
            found = banked(wide, jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf), jnp.float64), whole),
                           tokens)
        return {**found, "drawn": found["logits"]}

    assert_as_exact(as_given(dew), as_given(reference), draw,
                    "trained experts' logits and gradients over an exchange", seeds=16,
                    truth_fn=as_given(truth))


def test_a_sources_experts_written_apart_adapt_as_one_bank_and_save_as_each_experts_own(tmp_path):
    """An adapter over a Mixtral source's experts, which its checkpoint writes an expert apart
    (`block_sparse_moe.experts.3.w1.weight`, `WeightLayout.expert_index`) and Dew holds as one bank: its
    factors one pair a bank (`[experts, in, r]` and `[experts, r, out]`), saved under each expert's own
    names as PEFT adapts each expert's linear layer (`...experts.3.w1.lora_A.weight`, `[r, in]`), beside
    the head it trains whole (`modules_to_save`); merged, each expert's matrix is its own plus its own update
    (`W_e + s A_e B_e`, within two float32 reductions of its float64 sum); loaded, it computes what it
    computed; and a file that adapts some of a bank's experts loads as an adapter of those, which saves the
    file's tensors again, and whose factors count the work of those experts' tokens alone."""
    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    tokens = np.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]
    spec = LoRA(rank=2, modules=("w1", "w2", "w3"), alpha=4.0, trained=("lm_head",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    assert all(path[-2] == "experts" for path in adapter.targets), adapter.targets
    assert set(adapter.trained) == {"lm_head.weight"}, adapter.trained
    # Each B drawn off zero, so every expert's update moves its products.
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (np.random.default_rng(len(path)).normal(0.0, 0.2, leaf.shape).astype(leaf.dtype)
                            if path[-1].key == "lora_B" else leaf), adapter.variables["params"])
    variables = {**adapter.variables, "params": params}
    adapted = adapter.model.apply(variables, tokens)

    merged = adapter.merge(variables)
    whole = thaw(variables)
    for path, target in adapter.targets.items():
        node = whole
        for name in path:
            node = node[name]
        kernel, a, b = (np.asarray(node[key], np.float64) for key in ("kernel", "lora_A", "lora_B"))
        found = np.asarray(merged["params"][path[1]][path[2]][path[3]][path[4]]["kernel"])
        scale = adapter.scale(target)
        # Each expert's sum of its rank's products, its kernel and its scale's product rounded beside them.
        assert_fp32_reduction_bound(found, kernel + scale * np.einsum("eir,ero->eio", a, b),
                                    np.abs(kernel) + abs(scale) * np.einsum("eir,ero->eio", abs(a), abs(b)),
                                    terms=a.shape[-1] + 2)

    adapter.save(variables, tmp_path / "whole")
    written = load_file(tmp_path / "whole" / lora.PEFT_WEIGHTS)
    config = json.loads((tmp_path / "whole" / lora.PEFT_CONFIG).read_text())
    assert config["modules_to_save"] == ["lm_head"], config
    gate = ("params", "layers_0", "mlp", "experts", "gate_proj")
    held = {key: np.asarray(leaf) for key, leaf in
            zip(lora.FACTORS, (params[gate[1]][gate[2]][gate[3]][gate[4]][key] for key in lora.FACTORS),
                strict=True)}
    prefix = lora.PEFT_PREFIX + "model.layers.0.block_sparse_moe.experts"
    for expert in range(4):
        for key in lora.FACTORS:
            np.testing.assert_array_equal(written[f"{prefix}.{expert}.w1.{key}.weight"], held[key][expert].T)
    assert lora.PEFT_PREFIX + "lm_head.weight" in written
    loaded = LoRA.load(decoder.model, decoder.variables, tmp_path / "whole", layouts=decoder.layouts)
    np.testing.assert_array_equal(loaded.model.apply(loaded.variables, tokens), adapted)

    (tmp_path / "some").mkdir()
    (tmp_path / "some" / lora.PEFT_CONFIG).write_text((tmp_path / "whole" / lora.PEFT_CONFIG).read_text())
    save_file({key: value for key, value in written.items() if ".experts.3.w1." not in key},
              str(tmp_path / "some" / lora.PEFT_WEIGHTS), {"format": "pt"})
    some = LoRA.load(decoder.model, decoder.variables, tmp_path / "some", layouts=decoder.layouts)
    node = thaw(some.variables)
    for name in gate:
        node = node[name]
    for key in lora.FACTORS:
        np.testing.assert_array_equal(np.asarray(node[key]), held[key][:3])
    some.save(some.variables, tmp_path / "again")
    again = load_file(tmp_path / "again" / lora.PEFT_WEIGHTS)
    assert again.keys() == {key for key in written if ".experts.3.w1." not in key}
    for key, tensor in again.items():
        np.testing.assert_array_equal(tensor, written[key], key)
    # One of the bank's four experts, which an even routing's tokens reach a fourth as often as any.
    base, every, one = (adapted.model_flops(np.asarray([8, 8])) for adapted in (
        decoder.model, *(LoRA(rank=2, modules=(module,)).apply(
            decoder.model, decoder.variables, key=0, layouts=decoder.layouts).model
            for module in ("w2", "experts.3.w2"))))
    assert 0 < every - base == 4 * (one - base)


@pytest.mark.mesh(devices=2)
def test_a_gathered_loop_with_lora_reuses_its_enclosing_interceptor():
    """`Loop(gathered=True)` calls `model.apply` recursively (`loop_gathering.read_dtypes`) on a sharded
    training mesh: nested `Wrapped` calls reuse the enclosing interceptor instead of double-declaring
    `lora_A`."""
    import optax
    from model_support import TINY_DECODER

    from dew.data.dataset import Loader
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import PassReads, ResidualReads
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer

    def make(gathered: bool):
        rule = ResidualReads(1, PassReads(3))
        return CausalTransformer(**{"vocab_size": 37, **TINY_DECODER, "tie_embeddings": False,
                                    "mixture": Mixture(experts=4, top_k=2),
                                    "loop": Loop(3, step_norm=False, rule=rule, gathered=gathered)})

    toks = np.asarray(jax.random.randint(jax.random.key(0), (2, 9), 0, 37))
    spec = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), trained=("gate",))
    plain, gathered = make(gathered=False), make(gathered=True)
    plain_vars = nn.unbox(plain.init(jax.random.key(1), toks[:, :-1]))
    gathered_vars = nn.unbox(gathered.init(jax.random.key(1), toks[:, :-1]))
    plain_ad = spec.apply(plain, plain_vars, key=0)
    gathered_ad = spec.apply(gathered, gathered_vars, key=0)
    batch, step = {"text": jnp.asarray(toks)}, Step(jnp.int32(0), jax.random.key(2), None)

    def run_loss(ad):
        obj = LMObjective(ad.model, toks.shape[1] - 1, variables=ad.variables, ema_decay=None)
        trainer = Trainer(obj, optax.sgd(0.1), key=jax.random.key(3),
                          mesh=MeshSpec(fsdp=2).build(jax.devices()[:2]), layout=Layout(min_shard=1))
        data = Loader(train=lambda _p: iter([{"text": toks}]), val=None, records=2, batch=2)
        state = trainer.fit(data, steps=1, log_every=1)
        return obj.scalar_loss(jax.tree.map(np.asarray, state.variables), batch, step)[0]

    plain_loss = np.asarray([[run_loss(plain_ad)]], np.float64)
    gathered_loss = np.asarray([[run_loss(gathered_ad)]], np.float32)
    assert_fp32_reduction_bound(gathered_loss, plain_loss, np.abs(plain_loss) + 1.0, terms=64)
