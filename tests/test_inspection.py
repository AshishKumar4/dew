"""Live inspection (row 2317): what a run watches is summarized inside its step, from the arrays its commit
holds, and logged one log late; a run that watches nothing compiles its step unchanged."""


import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import test_run_budgets
from reference_error import assert_fp32_reduction_bound

from dew.training import Inspection, MeshSpec, Trainer, TrainerAdvanced, inspected

BATCH, RATE = 8, 0.25
FEATURES = test_run_budgets.FEATURES
ROWS = np.random.default_rng(0).normal(size=(BATCH, FEATURES)).astype(np.float32)


class Kept:
    def __init__(self):
        self.rows: dict[int, dict[str, float]] = {}

    def log(self, scalars, step):
        self.rows.setdefault(step, {}).update(scalars)

    def artifact(self, value, step):
        pass

    def close(self):
        pass


class Block(nn.Module):
    """A residual tanh layer, whose output a run watches by its kind."""

    @nn.compact
    def __call__(self, x, _=None):
        return x + jnp.tanh(nn.Dense(x.shape[-1], name="dense")(x)), None


class Stacked(nn.Module):
    """Three blocks, run as a remat-scanned stack (`nn.scan` over `nn.remat`) or one after another."""

    scanned: bool

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        if self.scanned:
            scan = nn.scan(nn.remat(Block), variable_axes={True: 0}, split_rngs={True: True}, length=3)
            x, _ = scan(name="blocks")(x, None)
        else:
            for _ in range(3):
                x, _ = Block()(x)
        return nn.Dense(1, name="head")(x)


def watched_run(model, inspection):
    from dew.inputs import Field, InputSpec
    from dew.objectives.supervised import Supervised

    objective = Supervised(model, lambda outputs, batch: jnp.square(outputs[:, 0]),
                           inputs=InputSpec(Field("x", (FEATURES,))))
    return Trainer(objective, optax.sgd(RATE), key=jax.random.key(0),
                   advanced=TrainerAdvanced(inspection=inspection))


def padding_invariant_summaries(tail, *, packed: bool = False, pipelined: bool = False,
                                warmup: bool = False) -> dict[str, float]:
    """A language model's watched MLP summaries over eight rows, two padded past their text: the pad id
    `tail` fills them, or, `packed`, its coordinates mark them unreal (no pad id) and `tail` is what
    they hold; `pipelined`, over two stages of two microbatches; `warmup`, an MLA decoder's indexer
    warm-up, whose loss is the indexer's alone."""
    from model_support import TINY_DECODER

    from dew.layout import coordinates
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import IndexerTraining, LMObjective
    from dew.registry import models

    model = (CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, head_dim=16,
                               mlp_features=64, max_seq_len=16, mixer={"class": "mla", "fields": {
                                   "q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8,
                                   "qk_rope_head_dim": 8, "v_head_dim": 8, "index_topk": None,
                                   "index_n_heads": 2, "index_head_dim": 16}}) if warmup
             else models.build("causal_transformer", vocab_size=64, **{**TINY_DECODER, "num_layers": 4},
                               num_kv_heads=2))
    indexer = {"indexer": IndexerTraining("warmup")} if warmup else {}
    staged = ({"microbatches": 2, "mesh": MeshSpec(fsdp=2, stage=2).build(jax.devices()[:4])}
              if pipelined else {})
    run = Trainer(LMObjective(model, 16, pad_id=None if packed else tail, **indexer), optax.sgd(RATE),
                  key=jax.random.key(0), advanced=TrainerAdvanced(inspection=Inspection(modules=("*MLP",),
                                                                                        targets=("params",))),
                  **staged)
    tokens = np.random.default_rng(1).integers(1, 63, size=(8, 17)).astype(np.int32)
    real = np.ones(tokens.shape, bool)
    real[1, 10:], real[6, 3:] = False, False
    tokens[~real] = tail
    batch = {"text": tokens, **({"text_coordinates": coordinates(valid=real, xp=np)} if packed else {})}
    return {name: value for name, value in inspected(run, batch).items() if "activations" in name}


@pytest.mark.parametrize("layout", ["padded", "packed", "indexer warm-up"])
def test_a_language_models_watched_layers_read_none_of_its_padding(layout):
    """A language model's watched layers summarize their outputs at its real tokens alone (row 2324): two
    rows padded past their text, once with one id and once with another, whose causal forward is the
    same at every real token and differs at the padding, give the same summary of each MLP to the bit,
    the padding marked by the pad id or by the batch's coordinates."""
    first, second = (padding_invariant_summaries(pad, packed=layout == "packed",
                                                 warmup=layout == "indexer warm-up") for pad in (0, 63))
    assert len(first) >= 12 and first == second


def test_a_watched_layers_cotangent_is_summarized_as_the_losses_cotangent_there():
    """With cotangents watched, a sampled step summarizes the loss's cotangent at each watched block's
    output (row 2324): the root mean square, mean and shares it logs are those of the cotangent Linen's
    own perturbation of the block's output receives under the same loss, from a probe's few numbers
    rather than a tensor of the output's size, within the float32 rounding of the step that sums them of
    that cotangent's float64 oracle; its gradients and activations are the unwatched step's to the bit."""

    class Perturbed(nn.Module):
        """`Stacked(scanned=False)`'s layers under its names, the second block's output perturbed, in its
        input's dtype."""

        @nn.compact
        def __call__(self, x):
            for index in range(3):
                x, _ = Block()(x)
                if index == 1:
                    x = self.perturb("block_1", x)
            return nn.Dense(1, name="head")(x)

    def logged(*, cotangents: bool) -> dict[str, float]:
        run = watched_run(Stacked(scanned=False), Inspection(modules=("Block_1",), targets=("grads",),
                                                             cotangents=cotangents))
        return inspected(run, {"x": ROWS})

    watched, unwatched = logged(cotangents=True), logged(cotangents=False)
    state, _, _ = watched_run(Stacked(scanned=False), None).place()
    params = jax.device_get(state.variables)["params"]
    with jax.enable_x64(new_val=True):
        wide, rows = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), (params, ROWS))
        perturbations = Perturbed().init(jax.random.key(0), rows)["perturbations"]

        def loss(perturbations):
            outputs = Perturbed().apply({"params": wide, "perturbations": perturbations}, rows)
            return jnp.mean(jnp.square(outputs[:, 0]))

        cotangent = np.asarray(jax.grad(loss)(perturbations)["block_1"], np.float64)
    expected = {"rms": np.sqrt(np.mean(np.square(cotangent))), "mean": np.mean(cotangent),
                "non_finite": np.mean(~np.isfinite(cotangent)), "zero_fraction": np.mean(cotangent == 0)}
    # The step's float32 forward, backward and sums of the cotangent's entries: at most ROWS.size roundings
    # along any of them, each of the entries' size (their RMS).
    for statistic in ("rms", "mean", "non_finite", "zero_fraction"):
        assert_fp32_reduction_bound(watched[f"inspect/cotangents/Block_1/{statistic}"], expected[statistic],
                                    expected["rms"], ROWS.size)
    assert {name: value for name, value in watched.items() if "/cotangents/" not in name} == unwatched


def test_an_adapter_leaves_a_module_it_does_not_reach_on_its_own_route():
    """An adapter's branch intercepts the modules it adapts and those holding them alone
    (`inspection.reaching`): a sparse attention, which no adapter of the projections and experts
    reaches, keeps the route sm103 prefers for it, forced by nothing (the branch, an interceptor on Flax's
    stack, was taken to reach every module, which forced each attention onto XLA's)."""
    from pathlib import Path

    from dew.interop.pretrained import Pretrained
    from dew.lora import LoRA
    from dew.nn.kernels import generation

    source = Path(__file__).resolve().parent / "fixtures" / "hf" / "qwen4-exp-tiny"
    decoder = Pretrained.load(source, dtype="bfloat16", param_dtype="bfloat16")
    modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    adapter = LoRA(rank=2, modules=modules).apply(decoder.model, decoder.variables, key=0,
                                                  layouts=decoder.layouts)
    with generation.assumed("sm103"), generation.routes() as taken:
        jax.eval_shape(adapter.model.apply, adapter.variables, jax.ShapeDtypeStruct((2, 256), jnp.int32))
    attention = [route for route in taken if route.choice.value == "attention"]
    assert attention, taken
    assert all(route.kernel == route.preferred and route.forced is None for route in attention), attention


def test_overlapping_installations_of_one_interceptor_keep_their_own_reach():
    """`inspection.reaching` installs an interceptor apart each time: one interceptor installed twice,
    nested, states each installation's reach, and the outer still states its own once the inner exits (two
    installations of one adapted model's branch, nested or on two threads, each keep theirs)."""
    from dew.nn import inspection
    from dew.nn.dense import intercepting

    def interceptor(next_fun, args, kwargs, context):
        return next_fun(*args, **kwargs)

    module = nn.Dense(1)
    with inspection.reaching(interceptor, lambda _: False):
        assert not intercepting(module)
        with inspection.reaching(interceptor, lambda _: True):
            assert intercepting(module)
        assert not intercepting(module)
    assert not intercepting(module)
