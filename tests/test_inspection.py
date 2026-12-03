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

from dew.data.dataset import Loader
from dew.training import Inspection, MeshSpec, Trainer, TrainerAdvanced, inspected

BATCH, RATE = 8, 0.25
FEATURES = test_run_budgets.FEATURES
ROWS = np.random.default_rng(0).normal(size=(BATCH, FEATURES)).astype(np.float32)
STATISTICS = ("mean", "rms", "abs_max")
QUARTERS = (np.random.default_rng(0).integers(-8, 9, size=(BATCH, FEATURES)) / 4).astype(np.float32)
"""Rows of quarters, over which every sum a summary of the step takes is exact in float32: no order of
summation moves it, so the step's summaries are NumPy's, bit for bit."""


class Pulled(test_run_budgets.Pulled):
    """`test_run_budgets`' weight pulled toward the batch's rows, whose gradient is 2 (w - the rows' mean)
    / FEATURES, starting at 1, 2, ... FEATURES, where no entry is zero."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.arange(1, FEATURES + 1, dtype=jnp.float32)}}


class Kept:
    def __init__(self):
        self.rows: dict[int, dict[str, float]] = {}

    def log(self, scalars, step):
        self.rows.setdefault(step, {}).update(scalars)

    def artifact(self, value, step):
        pass

    def close(self):
        pass


def stream(rows=ROWS):
    while True:
        yield {"x": rows}


def trainer(inspection, tracker=None):
    return Trainer(Pulled(), optax.sgd(RATE), key=jax.random.key(0), tracker=tracker,
                   advanced=TrainerAdvanced(inspection=inspection))


def trained(inspection, steps, rows=ROWS) -> dict[int, dict[str, float]]:
    tracker = Kept()
    trainer(inspection, tracker).fit(Loader(lambda partition: stream(rows), None, batch=BATCH, records=None),
                                     steps=steps, log_every=1, eval_every=None, checkpoint_every=None)
    return tracker.rows


def summary(values):
    """`dew.training.inspection`'s statistics of `values`, in their own dtype."""
    return {"mean": values.mean(), "rms": np.sqrt(np.square(values).mean()), "abs_max": np.abs(values).max()}


class Printing(Pulled):
    """`Pulled`, its loss printed from the step (`jax.debug.print`, a host callback)."""

    def loss(self, variables, batch, step):
        loss, aux = super().loss(variables, batch, step)
        jax.debug.print("loss {}", loss)
        return loss, aux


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


def outputs_of(run, layers):
    """Each block's output on the rows, from the run's own start, as the step's forward computes it."""
    state, _, _ = run.place()
    def blocks(module, name):
        return isinstance(module, Block)
    _, captured = run.objective.model.apply(jax.device_get(state.variables), jnp.asarray(ROWS),
                                            capture_intermediates=blocks, mutable=["intermediates"])
    leaves = jax.tree_util.tree_flatten_with_path(captured["intermediates"])[0]
    found = [np.asarray(leaf) for path, leaf in leaves if "__call__" in jax.tree_util.keystr(path)]
    # A scanned stack captures its blocks' outputs stacked on a first axis, in one leaf.
    return list(found[0]) if len(found) == 1 else found[:layers]


class Headed(nn.Module):
    """A module with a child named `output`, as a DiT's head is."""

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        return nn.Dense(1, name="output")(jnp.tanh(nn.Dense(x.shape[-1], name="hidden")(x)))


def accumulating(inspection, tracker=None, checkpoints=None, split=1, accumulation=2):
    """A trainer of `accumulation` `split`-microbatch steps an update, over four data shards, whose rows
    split in two."""

    return Trainer(Pulled(), optax.sgd(RATE), key=jax.random.key(0), tracker=tracker,
                   advanced=TrainerAdvanced(inspection=inspection),
                   accumulation=accumulation, split=split,
                   checkpoints=checkpoints, mesh=MeshSpec().build(jax.devices()[:4]))


def padding_invariant_summaries(tail, *, packed: bool = False, pipelined: bool = False,
                                warmup: bool = False) -> dict[str, float]:
    """A language model's watched MLP summaries over eight rows, two padded past their text: the pad id
    `tail` fills them, or, `packed`, its coordinates mark them unreal (no pad id) and `tail` is what
    they hold; `pipelined`, over two stages of two microbatches; `warmup`, an MLA decoder's indexer
    warm-up, whose loss is the indexer's alone."""
    from model_support import TINY_DECODER

    from dew.batch import coordinates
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


@pytest.fixture(scope="module")
def windows(tmp_path_factory):
    from objective_data import corpus_windows

    return corpus_windows(tmp_path_factory.mktemp("corpus"))
