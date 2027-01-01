"""LoRA's rsLoRA scaling and its branch dropout in training against PEFT's
own forward, backward and SGD steps over drawn token ids, factors and
masks (`tools/lora_peft_reference.py`'s runs), and a target that contracts
and produces several axes against a float64 oracle of its forward and its
factors' gradient."""

import contextlib
import dataclasses
import functools
import itertools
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
from model_support import attending, decode_steps, decode_with
from peft import LoraConfig, inject_adapter_in_model
from reference_error import (
    GateFailure,
    Inconclusive,
    as_given,
    assert_as_exact,
    assert_as_exact_over_orders,
    assert_fp32_reduction_bound,
    with_gradients,
)
from safetensors.numpy import load_file, save_file
from sampling_gate import assert_draws_as_declared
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
def test_the_base_models_logits_are_not_an_rslora_adapters():
    """The rsLoRA adapter's base model's logits are not its adapted ones (PEFT's), check 1 deciding against
    them: the adapter moves what the site compares. A test of its own beside the adapter's, which took 130 s
    with it (row 12374)."""
    decoder = Pretrained.load(LLAMA, dtype="float32")
    base = jax.jit(lambda tokens: decoder.model.apply(decoder.variables, tokens))
    reference_arm = peft_trained("rslora")

    def logits(arm):
        return as_given(lambda *inputs: {"logits": arm(*inputs)["logits"]})

    with pytest.raises(GateFailure) as failed:
        assert_as_exact(as_given(lambda tokens, *_: {"logits": base(tokens)}), logits(reference_arm),
                        drawn("rslora"), "the base logits as adapted ones", seeds=PEFT_SEEDS["rslora"],
                        truth_fn=logits(reference_arm))
    assert not isinstance(failed.value, Inconclusive)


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


DROPOUT_SEEDS = 4
"""The dropout site's declared training steps (the sampling gate's): a kept share off 1 - p by six of one
step's standard deviations, the bound the site held before the gate, fails."""


@attending("reference")
def test_a_training_step_drops_each_branch_input_at_the_adapters_rate():
    """A training step draws a dropout of its own on each of the six targets'
    branch inputs at the adapter's rate: each nonzero input entry kept at
    1 - p as a fair draw would (the sampling gate, over DROPOUT_SEEDS steps),
    each target's mask its own and each step's its own, and the same step the
    same masks."""
    branch_draws = peft_reference().branch_draws
    adapter, reference = adapted("dropout")
    tokens, rate = reference["input_ids"], adapter.dropout
    first, again = branch_draws(adapter, tokens, STEP), branch_draws(adapter, tokens, STEP)
    later = branch_draws(adapter, tokens, Step(step=jnp.int32(1), key=jax.random.key(2), ema=None))
    assert len(first) == 6
    for name, (x, output) in first.items():
        mask = output != 0
        # A zero input would hide whether the dropout kept it.
        assert np.all(x != 0), name
        np.testing.assert_array_equal(again[name][1], output, err_msg=name)
        assert not np.array_equal(later[name][1] != 0, mask), name

    def counts(seed):
        # A zero input is dropped or kept alike, so only the nonzero entries are draws.
        drawn = branch_draws(adapter, tokens, Step(step=jnp.int32(seed), key=jax.random.key(seed), ema=None))
        kept = sum(int(np.count_nonzero(output)) for _, output in drawn.values())
        return np.asarray([kept, sum(int(np.count_nonzero(x)) for x, _ in drawn.values()) - kept])

    assert_draws_as_declared(counts, (1 - rate, rate), "branch dropout", seeds=DROPOUT_SEEDS)
    masks = [output != 0 for _, output in first.values()]
    for one, other in itertools.combinations(masks, 2):
        assert one.shape != other.shape or not np.array_equal(one, other)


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
        layer = inject_adapter_in_model(config, Flattened()).to(dtype).proj
        with torch.no_grad():
            layer.base_layer.weight.copy_(torch.tensor(kernel.reshape(48, 30).T))
            layer.base_layer.bias.copy_(torch.tensor(bias.reshape(30)))
            layer.lora_A["default"].weight.copy_(torch.tensor(a.reshape(48, 4).T))
            layer.lora_B["default"].weight.copy_(torch.tensor(b.reshape(4, 30).T))
        out = layer(torch.tensor(x.reshape(16, 48)))
        out.backward(torch.tensor(cotangent.reshape(16, 30)))
        return {"the output": out.detach().numpy().reshape(16, 5, 6),
                "lora_A's gradient": layer.lora_A["default"].weight.grad.numpy().T.reshape(6, 8, 4),
                "lora_B's gradient": layer.lora_B["default"].weight.grad.numpy().T.reshape(4, 5, 6)}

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


@attending("reference")
def test_an_adapter_training_one_shard_of_a_table_moves_that_shards_rows_alone(tmp_path):
    """An adapter that trains one shard of an n-gram table its source writes in equal row shards
    (`engram.ShardedTable`, `...ngram_embedding.shard_2`): lookups of that shard's rows read the adapter's,
    so a gradient step moves them alone, and the model computes what its merge computes (the shard's trained
    leaf was read by nothing: it never moved). The shard's leaf is a lookup's table as the table is: AdamW
    steps it and a gathered region reads its rows where they lie (row 19352: declared a batch of matrices,
    Muon stepped it). Over a bfloat16 table, the shards' float32 master sums each row's lookups at its own
    width: its gradient is the one over the same table stored in float32, bit for bit, at tokens reading
    each of their rows some sixty times (row 19353: the master was cast to the table's bfloat16 before the
    lookup, whose gradient summed in bfloat16)."""
    from dew.nn.sharding import boxed, boxed_axes, declared_axes, looked_up, stored_path
    from dew.optim import muon_partition

    source = ROOT / "tests" / "fixtures" / "hf" / "qwen4-exp-tiny"
    decoder = Pretrained.load(source, dtype="float32")
    tokens = np.asarray(np.load(source / "input_ids.npy"))
    adapter = LoRA(rank=2, modules=("value_proj",), trained=("shard_2",)).apply(
        decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    ((name, layout),) = adapter.trained.items()
    variables = adapter.variables

    @jax.jit
    def loss(params):
        return jnp.sum(jnp.square(adapter.model.apply({**variables, "params": params}, tokens)))

    # The shard's rows alone stepped: the factors, their update still zero, leave the merge the base's.
    stepped = {**variables, "params": jax.tree_util.tree_map_with_path(
        lambda path, leaf, step: leaf - 0.01 * step if path[-1].key == lora.KEPT_EXPERTS else leaf,
        variables["params"], jax.grad(loss)(variables["params"]))}
    before, after = (_leaf(adapter.merge(tree), layout.paths[0]) for tree in (variables, stepped))
    assert not np.array_equal(after[2], before[2])
    np.testing.assert_array_equal(np.delete(after, 2, axis=0), np.delete(before, 2, axis=0))
    np.testing.assert_array_equal(jax.jit(adapter.model.apply)(stepped, tokens),
                                  jax.jit(decoder.model.apply)(adapter.merge(stepped), tokens))
    adapter.save(stepped, tmp_path)
    np.testing.assert_array_equal(load_file(tmp_path / lora.PEFT_WEIGHTS)[lora.PEFT_PREFIX + name], after[2])

    kept = (*layout.paths[0][:-1], lora.KEPT_EXPERTS)
    with boxed(boxed_axes(jax.eval_shape(adapter.model.init, jax.random.key(0), tokens))):
        placed = [reason for path, reason in muon_partition(variables["params"]).items()
                  if lora.KEPT_EXPERTS in path]
        assert looked_up(kept, 3)
        # One shard `[1, rows, features]`: the vocabulary on its rows, where a mesh splits them, not on its
        # leading axis of one, which splits nothing and leaves it and its moments whole on every device
        # (row 19398).
        axes = declared_axes(stored_path(tuple(map(jax.tree_util.DictKey, kept))), 3)
        assert axes == (None, "vocab", "embed"), axes
    assert placed and all(reason.startswith("adamw") for reason in placed), placed

    low = Pretrained.load(source, dtype="bfloat16", param_dtype="bfloat16")
    every = LoRA(rank=2, modules=("value_proj",), trained=tuple(f"shard_{part}" for part in range(4))).apply(
        low.model, low.variables, key=0, layouts=low.layouts)
    repeated = np.full((2, 64), 5, np.int32)
    masters = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), every.variables["params"])

    def gradient(frozen):
        def loss(params):
            logits = every.model.apply({**every.variables, FROZEN: frozen, "params": params}, repeated)
            return jnp.sum(jnp.square(jnp.asarray(logits, jnp.float32)))
        return _leaf(jax.jit(jax.grad(loss))(masters), kept[1:])

    table = layout.paths[0][1:]
    wide = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf.astype(jnp.float32) if tuple(key.key for key in path) == table else leaf,
        every.variables[FROZEN])
    assert _leaf(every.variables[FROZEN], table).dtype == jnp.bfloat16
    np.testing.assert_array_equal(gradient(every.variables[FROZEN]), gradient(wide))


def _kept_moved(params):
    """`params` with each bank's trained experts (`lora.KEPT_EXPERTS`) moved off the bank's own rows."""
    def moved(path, leaf):
        return leaf + 0.25 if any(getattr(key, "key", None) == lora.KEPT_EXPERTS for key in path) else leaf
    return jax.tree_util.tree_map_with_path(moved, params)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("draw, module", [(False, "w2"), (True, "w2"), (True, "experts.1.w2")],
                         ids=["a decode", "a draw", "a draw adapting one expert"])
def test_a_scanned_decode_reads_each_layers_trained_expert_as_its_merge_holds_it(draw, module):
    """A scanned decode of an adapter training expert 3 of each layer's bank whole (`...experts.3.w1`, both
    layers'): its logits are the merged weights' bit for bit, the trained expert set into its layer's bank,
    or in a draw (a server's step, a generation: `moe.inference_exchanges`), whose bank is read in place a
    layer at a time (`expert_parameters.Layered`), the rows routed to it going through its own matrix (row
    19322: the banked read refused the trained experts)."""
    from dew.nn.moe import inference_exchanges

    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    tokens = jnp.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]
    spec = LoRA(rank=2, modules=(module,), trained=("experts.3.w1",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    assert len(adapter.trained) == 2
    variables = {**adapter.variables, "params": _kept_moved(adapter.variables["params"])}
    with inference_exchanges() if draw else contextlib.nullcontext():
        adapted = decode_with(decode_steps(adapter.model), variables, tokens[:, :5], tokens[:, 5:])
        merged = decode_with(decode_steps(decoder.model), adapter.merge(variables), tokens[:, :5],
                             tokens[:, 5:])
    np.testing.assert_array_equal(adapted, merged)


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


@pytest.mark.parametrize("held", [lambda tree: tree, jax.device_get], ids=["on the device", "on the host"])
def test_an_adapter_training_an_expert_whole_serves_quantized_as_its_merge_served_quantized(held):
    """An adapter training one expert's gate whole over a mixture, quantized for serving (Qwix's PTQ) from the
    device's arrays or the host's: the layer's gate bank, stored quantized, takes the trained expert quantized
    by the bank's own recipe where the layer reads it, each expert's matrix by its own columns, so the adapter
    serves what its merge served quantized serves (row 21803: the trained rows were set into the bank's
    annotation as into an array, which refused; row 21834: into the host's codes, which hold no `.at`)."""
    from dew.quantization import Quantization, quantize_for_serving

    model, variables, layouts = _mixture(1, 4, 64, 128)
    adapter = LoRA(rank=2, modules=("lm_head",), trained=("experts.3.gate_proj",)).apply(
        model, variables, key=0, layouts=layouts)
    # The head's update none, so its quantized product is the merge's alike; the trained expert's moved.
    trained = {**adapter.variables, "params": jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.zeros_like(leaf) if getattr(path[-1], "key", None) == "lora_B" else leaf,
        _kept_moved(adapter.variables["params"]))}
    tokens = jnp.asarray(np.random.default_rng(21803).integers(0, 64, (2, 6)), jnp.int32)
    spec = Quantization(weight_only=True)
    served = {"adapted": quantize_for_serving(adapter.model, held(trained), spec, tokens),
              "merged": quantize_for_serving(model, adapter.merge(trained), spec, tokens),
              "base": quantize_for_serving(model, variables, spec, tokens)}
    logits = {name: np.asarray(jnp.asarray(made.apply(tree, tokens), jnp.float32))
              for name, (made, tree) in served.items()}
    np.testing.assert_array_equal(logits["adapted"], logits["merged"])
    assert np.abs(logits["adapted"] - logits["base"]).max() > 0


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
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics

    recipe = None if case == "dropout" else LowPrecision(recipe="nvfp4", roles=("experts",),
                                                         tensor_scaling=case)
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


@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_mxfp8_draw_reads_a_trained_expert_beside_its_banks_and_draws_its_merges_logits():
    """A draw's scanned decode of an adapter training one expert's gate whole under MXFP8 experts, whose
    scales are each block's own: compiled for a B300, its step makes no more of a layer's whole banks than
    the base's step does (a recipe composed the trained expert into a copy of every bank a token), and its
    logits, interpreted, are the merged weights' bit for bit."""
    from kernel_compile import _device, compiling_for
    from model_support import allocated_cache

    from dew.nn.kernels import generation
    from dew.nn.moe import inference_exchanges
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics
    from dew.telemetry import hlo

    layers, experts, width, hidden = 2, 4, 128, 256
    recipe = LowPrecision(recipe="mxfp8", roles=("experts",))
    with generation.run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=recipe)):
        model, variables, layouts = _mixture(layers, experts, width, hidden)
        adapter = LoRA(rank=2, modules=("lm_head",), trained=("experts.3.gate_proj",)).apply(
            model, variables, key=0, layouts=layouts)
        trained = {**adapter.variables, "params": _kept_moved(adapter.variables["params"])}

        def copies(model, variables) -> int:
            """The instructions of a step's compiled program that make a gate bank of one layer's."""
            def step(variables, cache, ids):
                return model.apply({**variables, "cache": cache}, ids, decode=True, mutable=["cache"])

            held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), variables)
            cache = jax.eval_shape(lambda tree: allocated_cache(model, tree, 1), held)
            traced = jax.jit(step).trace(held, cache, jax.ShapeDtypeStruct((1, 1), jnp.int32))
            compiled = traced.lower().compile()
            views = {"parameter", "bitcast", "get-tuple-element"}
            return sum(sorted(size for size in each.proto.shape.dimensions if size > 1)
                       == [experts, width, hidden] and each.opcode not in views
                       for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module))

        with compiling_for("sm103", _device("sm103")), inference_exchanges():
            assert copies(adapter.model, trained) <= copies(model, variables)
        tokens = jnp.asarray(np.random.default_rng(19348).integers(0, 64, (2, 6)), jnp.int32)
        with inference_exchanges():
            adapted, merged = (decode_with(decode_steps(model), held, tokens[:, :5], tokens[:, 5:])
                               for model, held in ((adapter.model, trained),
                                                   (model, adapter.merge(trained))))
    np.testing.assert_array_equal(adapted, merged)


def test_a_dispatchs_rows_part_by_group_each_projected_once():
    """A dispatch's rows, sorted by group as their sizes count them, part into the runs of some groups and of
    the others (`expert_routes.Groups.parted`): each run's rows first, group by group as its own sizes count
    them, each row of one run alone, and every row landed by its run's order where it stood, at groups of no
    row, neighbours, the first and the last, and rows past every group; so a draw of an expert layer an
    adapter trains some experts of asks its products for each row once, its trained experts' through their
    own matrices, where the banks projected those rows too, for nothing."""
    from dew.nn import value_experts
    from dew.nn.expert_routes import Groups
    from dew.nn.kept_slices import BankProjection, Kept, KeptSite, beside_kept
    from dew.nn.moe import inference_exchanges

    rng = np.random.default_rng(19343)
    for ids in ((0,), (2, 3), (0, 4, 5), (1, 3, 5), tuple(range(6))):
        for _ in range(4):
            sizes = rng.integers(0, 4, 6) * rng.integers(0, 2, 6)
            rows = int(sizes.sum()) + int(rng.integers(0, 3)) + 1
            of = np.append(np.repeat(np.arange(6), sizes), np.full(rows - sizes.sum(), 6))
            runs = Groups(ids, 6).parted(jnp.asarray(sizes, jnp.int32), rows)
            seen = []
            for run, groups in zip(runs, (range(6), ids), strict=True):
                order, counts = np.asarray(run.order), np.asarray(run.sizes)
                assert sorted(order) == list(range(rows))
                taken = order[:counts.sum()]
                np.testing.assert_array_equal(of[taken], np.repeat(list(groups), counts))
                seen += list(taken)
            assert sorted(seen) == list(range(int(sizes.sum()))), (ids, sizes)

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Counted(BankProjection):
        """A projection of a draw's runs counting the rows each run asks for."""

        asked: list

        def __call__(self, tokens, sizes, ids, parameters):
            self.asked.append(int(sizes.sum()))
            return jnp.zeros((ids.shape[0], 6)), ()

    tokens, bank, own = (jnp.asarray(rng.integers(-3, 4, shape), jnp.float32)
                         for shape in ((9, 5), (4, 5, 6), (2, 5, 6)))
    sizes, ids = jnp.asarray([3, 2, 0, 4], jnp.int32), jnp.asarray([0] * 3 + [1] * 2 + [3] * 4, jnp.int32)
    site, asked = KeptSite.of((Kept((0, 3), own),), 4), []
    plain = value_experts.ValueProjection('auto', None, jnp.float32, (False,))
    with inference_exchanges():
        beside_kept(Counted('auto', None, jnp.float32, (False,), asked=asked), site, tokens, sizes, ids,
                    (bank, own))
        found, _ = dataclasses.replace(plain, kept=site)(tokens, sizes, ids, (bank, own))
    assert sum(asked) == tokens.shape[0], asked
    np.testing.assert_array_equal(
        found, plain(tokens, sizes, ids, (bank.at[jnp.asarray([0, 3])].set(own),))[0])


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("trained", ["gate_proj", "down_proj"])
def test_a_scanned_decode_of_trained_experts_launches_its_layers_products_as_its_base_does(trained):
    """A draw's scanned decode step of an adapter training one expert's gate or down matrix whole in each
    layer, compiled for a B300: the launches reading the layers' stacks where they lie are the base step's,
    its grouped products on Rime's, the fused one named or not, and no instruction makes a layer's bank
    (setting the trained expert into its layer's bank copied every expert of it a token; an update of one
    projection's rows ran the layer's three apart, a named fused product refused)."""
    from kernel_compile import _device, compiling_for
    from model_support import allocated_cache

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.moe import inference_exchanges
    from dew.telemetry import hlo

    layers, experts, width, hidden = 2, 4, 256, 512
    model, variables, layouts = _mixture(layers, experts, width, hidden)
    adapter = LoRA(rank=2, modules=("lm_head",), trained=(f"experts.3.{trained}",)).apply(
        model, variables, key=0, layouts=layouts)
    # Every layer's experts one stack, read at the iteration's layer.
    sides = ((width, hidden), (hidden, width))

    def lowered(model, variables):
        def step(variables, cache, ids):
            return model.apply({**variables, "cache": cache}, ids, decode=True, mutable=["cache"])

        held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), variables)
        cache = jax.eval_shape(lambda tree: allocated_cache(model, tree, 1), held)
        return jax.jit(step).trace(held, cache, jax.ShapeDtypeStruct((1, 1), jnp.int32)).lower()

    def reading(program):
        """The launches of `program` that read a stack in place, each with how many it reads."""
        read = ((call.name, sum(shape[-2:] in sides and np.prod(shape[:-2]) == layers * experts
                                for shape, _ in call.signature[0])) for call, _ in kernel_launches(program))
        return sorted(each for each in read if each[1])

    found = []
    for named in ({}, {"gated_mlp": "fused"}):
        with compiling_for("sm103", _device("sm103")), inference_exchanges(), generation.chosen(**named):
            adapted = lowered(adapter.model, adapter.variables)
            found.append(reading(lowered(model, variables)))
            assert found[-1] and reading(adapted) == found[-1]
            compiled = adapted.compile()
        views = {"parameter", "bitcast", "get-tuple-element"}
        made = [each for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
                if each.opcode not in views and sorted(size for size in each.proto.shape.dimensions
                                                       if size > 1) == [experts, width, hidden]]
        assert not made, [each.name for each in made]
    # The fused product named runs the same grouped products: Rime's take the gated MLP apart.
    assert found[1] == found[0]


@attending("reference")
def test_an_adapters_slices_no_product_reads_or_two_tensors_disagree_on_are_refused(tmp_path):
    """A leaf's slices an adapter would train alone, of a module that hands its reader none (GPT-OSS's experts
    under a layout naming one expert's packed gate and up), refused as the model is first traced: the trained
    slices were read by nothing. And a saved adapter whose tensors write one expert twice, in its whole bank
    or alone beside a packed pair, loads where the two agree and is refused where they differ, no one of
    them dropped unread."""
    source = ROOT / "tests" / "fixtures" / "hf" / "gpt-oss-tiny"
    decoder = Pretrained.load(source, dtype="float32")
    bank = ("params", "layers_0", "mlp", "experts", "gate_up_proj")
    alone = lora.WeightLayout("experts.1.gate_up", (bank,), _leaf(decoder.variables, bank).shape[1:],
                              expert_index=1)
    adapter = LoRA(rank=2, modules=("q_proj",), trained=("experts.1.gate_up",)).apply(
        decoder.model, decoder.variables, key=0, layouts={**decoder.layouts, "experts.1.gate_up": alone})
    with pytest.raises(ValueError):
        jax.eval_shape(adapter.model.apply, adapter.variables, jnp.zeros((1, 2), jnp.int32))

    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    gates = ("params", "layers_0", "mlp", "experts", "gate_proj", "kernel")
    layouts = {**decoder.layouts, **_joined_inputs(decoder.layouts), "layers.0.gates": lora.WeightLayout(
        "layers.0.gates.weight", (gates,), _leaf(decoder.variables, gates).shape)}
    for other in ("layers.0.gates", "layers.0.block_sparse_moe.experts.3.w1"):
        spec = LoRA(rank=2, modules=("w2",), trained=(other, "layers.0.block_sparse_moe.experts.3.wi"))
        adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=layouts)
        adapter.save(adapter.variables, tmp_path)
        LoRA.load(decoder.model, decoder.variables, tmp_path, layouts=layouts)
        tensors = load_file(tmp_path / lora.PEFT_WEIGHTS)
        ((joined, tensor),) = ((name, tensor) for name, tensor in tensors.items() if ".wi" in name)
        save_file({**tensors, joined: tensor + 1.0}, tmp_path / lora.PEFT_WEIGHTS)
        with pytest.raises(ValueError):
            LoRA.load(decoder.model, decoder.variables, tmp_path, layouts=layouts)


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


@attending("reference")
def test_a_sources_value_experts_adapt_as_one_bank_and_save_as_each_experts_own(tmp_path):
    """An adapter over K2 Horizon's routed value experts, which its checkpoint writes an expert apart
    (`self_attn.v_experts.3.weight`) and Dew holds as one bank (`value_experts.RoutedValues`' `v_proj`): its
    factors one pair a bank, added in the values' dispatch, so it moves the logits; merged, each expert's
    matrix is its own plus its own update; saved under each expert's own PEFT names and loaded, it computes
    what it computed; and its factors' work counts each token's chosen experts (row 19354: no value bank was
    an expert bank, so an adapter refused it and the bank's update ran for none)."""
    from dew.nn.flops import projection_flops

    source = ROOT / "tests" / "fixtures" / "hf" / "k2-horizon-mova-tiny"
    decoder = Pretrained.load(source, dtype="float32")
    tokens = np.asarray(np.load(source / "input_ids.npy"))[:, :8]
    names = tuple(f"v_experts.{expert}" for expert in range(4))
    adapter = LoRA(rank=2, modules=names, alpha=4.0).apply(decoder.model, decoder.variables, key=0,
                                                         layouts=decoder.layouts)
    assert adapter.targets and all(path[-2:] == ("experts", "v_proj") for path in adapter.targets)
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (np.random.default_rng(len(path)).normal(0.0, 0.2, leaf.shape).astype(leaf.dtype)
                            if path[-1].key == "lora_B" else leaf), adapter.variables["params"])
    variables = {**adapter.variables, "params": params}
    adapted = adapter.model.apply(variables, tokens)
    assert not np.array_equal(adapted, decoder.model.apply(decoder.variables, tokens))

    merged, whole = adapter.merge(variables), thaw(variables)
    for path, target in adapter.targets.items():
        kernel, a, b = (np.asarray(_leaf(whole, (*path, key)), np.float64)
                        for key in ("kernel", *lora.FACTORS))
        scale = adapter.scale(target)
        assert_fp32_reduction_bound(_leaf(merged, (*path, "kernel")),
                                    kernel + scale * np.einsum("eir,ero->eio", a, b),
                                    np.abs(kernel) + abs(scale) * np.einsum("eir,ero->eio", abs(a), abs(b)),
                                    terms=a.shape[-1] + 2)

    adapter.save(variables, tmp_path)
    written = load_file(tmp_path / lora.PEFT_WEIGHTS)
    layers = sorted({int(path[1].removeprefix("layers_")) for path in adapter.targets})
    assert written.keys() == {f"{lora.PEFT_PREFIX}model.layers.{layer}.self_attn.{name}.{factor}.weight"
                              for layer in layers for name in names for factor in lora.FACTORS}
    loaded = LoRA.load(decoder.model, decoder.variables, tmp_path, layouts=decoder.layouts)
    np.testing.assert_array_equal(loaded.model.apply(loaded.variables, tokens), adapted)

    lengths = np.asarray([8, 8])
    chosen = lengths * decoder.model.value_experts.top_k
    expected = sum(projection_flops(chosen, sum(_leaf(whole, (*path, "kernel")).shape[1:]), 2)
                   for path in adapter.targets)
    assert adapter.model.model_flops(lengths) - decoder.model.model_flops(lengths) == expected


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
