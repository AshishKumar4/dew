"""LoRA's rsLoRA scaling and its branch dropout in training against PEFT's
own forward, backward and SGD steps over drawn token ids, factors and
masks (`tools/lora_peft_reference.py`'s runs), and a target that contracts
and produces several axes against a float64 oracle of its forward and its
factors' gradient."""

import contextlib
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
from dew.batch import FROZEN, merge, thaw
from dew.interop.pretrained import Pretrained
from dew.lora import Adapter, LoRA, Target
from dew.nn.backbones.layer_names import Deferred
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.optim import Optax, OptimConfig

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


@attending("reference")
def test_an_adapter_training_one_expert_of_a_bank_whole_moves_that_expert_alone_and_saves_it(tmp_path):
    """An adapter that trains one expert of a Mixtral source's bank whole (`LoRA.trained` naming
    `...experts.3.w1`, which its checkpoint writes apart, `WeightLayout.expert_index`): the bank stays frozen
    and the expert trains as a leaf of its own (`lora.KEPT_EXPERTS`), so a gradient step moves its matrix
    alone, every other expert of the bank as it was; merged, the bank holds the trained expert at its row;
    saved, the expert's own tensor is the trained one (row 19306: the bank trained whole while a save wrote
    the expert alone)."""
    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    tokens = np.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]
    spec = LoRA(rank=2, modules=("w2",), trained=("layers.0.block_sparse_moe.experts.3.w1",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    (name,) = adapter.trained
    variables = adapter.variables

    def loss(params):
        return jnp.sum(jnp.square(adapter.model.apply({**variables, "params": params}, tokens)))

    gradient = jax.grad(loss)(variables["params"])
    stepped = {**variables, "params": jax.tree.map(lambda leaf, step: leaf - 0.01 * step,
                                                   variables["params"], gradient)}
    gate = ("layers_0", "mlp", "experts", "gate_proj", "kernel")

    def bank(tree):
        return np.asarray(functools.reduce(lambda node, key: node[key], gate, adapter.merge(tree)["params"]))

    before, after = bank(variables), bank(stepped)
    assert not np.array_equal(after[3], before[3])
    np.testing.assert_array_equal(np.delete(after, 3, axis=0), np.delete(before, 3, axis=0))
    adapter.save(stepped, tmp_path)
    written = load_file(tmp_path / lora.PEFT_WEIGHTS)
    np.testing.assert_array_equal(written[lora.PEFT_PREFIX + name], after[3].T)


def _kept_moved(params):
    """`params` with each bank's trained experts (`lora.KEPT_EXPERTS`) moved off the bank's own rows."""
    def moved(path, leaf):
        return leaf + 0.25 if any(getattr(key, "key", None) == lora.KEPT_EXPERTS for key in path) else leaf
    return jax.tree_util.tree_map_with_path(moved, params)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_scanned_decode_reads_each_layers_trained_expert_as_its_merge_holds_it():
    """A scanned decode of an adapter training expert 3 of each layer's bank whole (`...experts.3.w1`, both
    layers'): the bank, read in place a layer at a time (`dew.nn.moe.Layered`), reads each layer's trained
    expert at its row, so the decode's logits are the merged weights' bit for bit (row 19322: the banked read
    refused the trained experts)."""
    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    tokens = jnp.asarray(np.load(MIXTRAL / "input_ids.npy"))[:, :8]
    spec = LoRA(rank=2, modules=("w2",), trained=("experts.3.w1",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    assert len(adapter.trained) == 2
    variables = {**adapter.variables, "params": _kept_moved(adapter.variables["params"])}
    adapted = decode_with(decode_steps(adapter.model), variables, tokens[:, :5], tokens[:, 5:])
    merged = decode_with(decode_steps(decoder.model), adapter.merge(variables), tokens[:, :5], tokens[:, 5:])
    np.testing.assert_array_equal(adapted, merged)


@attending("reference")
def test_a_save_writes_a_banks_trained_expert_off_its_own_leaf_building_no_bank(tmp_path):
    """A save of an adapter training one expert of each layer's bank whole writes each expert off its own
    leaf (`lora.KEPT_EXPERTS`): the frozen banks, held as leaves an export builds as it reads them
    (`Deferred`), are never built (row 19323: a save composed every layer's bank anew, a second bank resident
    beside the first, to write one row)."""
    decoder = Pretrained.load(MIXTRAL, dtype="float32")
    spec = LoRA(rank=2, modules=("w2",), trained=("experts.3.w1",))
    adapter = spec.apply(decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
    params = _kept_moved(adapter.variables["params"])
    built: list[tuple] = []

    def held(path, leaf):
        keys = tuple(getattr(key, "key", None) for key in path)
        if keys[-2:] != ("gate_proj", "kernel"):
            return leaf
        return Deferred(leaf.shape, leaf.dtype, lambda: built.append(keys) or leaf)

    frozen = jax.tree_util.tree_map_with_path(held, adapter.variables[FROZEN])
    adapter.save({**adapter.variables, "params": params, FROZEN: frozen}, tmp_path)
    assert not built
    written = load_file(tmp_path / lora.PEFT_WEIGHTS)
    for name, layout in adapter.trained.items():
        kept = functools.reduce(lambda node, key: node[key], (*layout.paths[0][:-1], lora.KEPT_EXPERTS),
                                {"params": params})
        np.testing.assert_array_equal(written[lora.PEFT_PREFIX + name], np.asarray(kept)[0].T)


def test_a_sources_experts_written_apart_adapt_as_one_bank_and_save_as_each_experts_own(tmp_path):
    """An adapter over a Mixtral source's experts, which its checkpoint writes an expert apart
    (`block_sparse_moe.experts.3.w1.weight`, `WeightLayout.expert_index`) and Dew holds as one bank: its
    factors one pair a bank (`[experts, in, r]` and `[experts, r, out]`), saved under each expert's own
    names as PEFT adapts each expert's linear layer (`...experts.3.w1.lora_A.weight`, `[r, in]`), beside
    the head it trains whole (`modules_to_save`); merged, each expert's matrix is its own plus its own update
    (`W_e + s A_e B_e`, within two float32 reductions of its float64 sum); loaded, it computes what it
    computed; and a file that adapts some of a bank's experts loads with zero factors for the rest, which
    update nothing."""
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
        np.testing.assert_array_equal(np.asarray(node[key])[3], 0)
        np.testing.assert_array_equal(np.asarray(node[key])[:3], held[key][:3])
