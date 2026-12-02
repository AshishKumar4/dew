"""A plan keeping each layer's gathered compute weights for its backward (`Rung.gathered`, row 14441): the
offline frontier lists it where the plan's own recompute gathers them again, and a run whose rung record
states it trains what the run gathering them again trains."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import TINY_DECODER
from placement_parity import layouts_agree, x64
from test_compile_ahead import BATCH, SEQ_LEN, TINY_SHARD, VOCAB, fine_tune, gpus
from test_plan import token_files, windows
from token_support import token_rows

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.telemetry.instrumentation import weight_gathers
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training._candidates import step_weights


def test_a_frontier_lists_its_plan_keeping_the_gathered_weights_where_its_backward_gathers_them_again():
    """A step over two compile-only H100s whose fsdp splits every weight of its layers (`min_shard`), its
    layers unrolled (`layer_scan='plain'`) and recomputed whole ('full'), planned ahead with its frontier:
    the plan's compile gathers the layers' matrices again in its backward, its recompute's
    (`Probe.weight_gathers`), so the frontier lists the plan keeping each layer's gathered compute weights for
    its backward (`Rung.gathered`) at the plan's split and rung, another program: it gathers in its forward
    what the plan does, no matrix again in its backward (the split vectors it still gathers there are no
    product's operands, which the seam names), and holds the kept copies beside the plan's (row 14441).
    Where the plan's compile gathers no weight again, the decoder on one device, no such place is listed.
    An unrolled stack's: a scanned run's products are the partitioner's, which gather through no kept
    copy."""
    from dew.nn.kernels import generation
    from dew.training.ahead import compile_ahead

    def planned(trainer):
        with generation.chosen(layer_scan="plain"):
            return compile_ahead(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1), frontier=True).plan

    mesh = MeshSpec(fsdp=2).build(gpus("sm90", 2))
    model = models.build("causal_transformer", vocab_size=VOCAB, **{**TINY_DECODER, "emb_features": 256},
                         remat="full", num_kv_heads=2)
    split = planned(Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                            advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, tolerance=1.0))))
    shapes = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, SEQ_LEN), jnp.int32))["params"]
    # The bytes of the least matrix of its layers, which a gather of it moves whole.
    matrix = min(leaf.dtype.itemsize * math.prod(leaf.shape)
                 for path, leaf in jax.tree_util.tree_leaves_with_path(shapes)
                 if "layers_" in jax.tree_util.keystr(path) and len(leaf.shape) == 2)
    [kept] = [probe for probe in split["frontier"] if probe.get("gathered")]
    [admitted] = [probe for probe in split["probes"] if probe["fits"]][-1:]
    assert (kept["split"], kept["remat"]) == (split["split"], split["remat"]), (kept, split)
    assert kept["temp"] > admitted["temp"], (kept["temp"], admitted["temp"])
    gathers, again = kept["weight_gathers"], admitted["weight_gathers"]
    assert gathers["forward"] == again["forward"], (gathers, again)
    assert gathers["backward"] < matrix <= again["backward"], (gathers, again, matrix)
    whole = planned(fine_tune(MeshSpec().build(gpus("sm90", 1)), remat="full"))
    assert not any(probe.get("gathered") for probe in whole["frontier"]), whole["frontier"]


def test_a_frontier_over_a_plan_keeping_its_gathered_weights_compiles_no_sibling_of_it(tmp_path, monkeypatch):
    """The frontier's step over two compile-only H100s splitting every weight of its layers, planned again
    from its rung record, as recorded and then with the record keeping each layer's gathered compute weights
    (`Rung.gathered`): the first plan regathers them and its frontier compiles the sibling keeping them and
    lists it; the second keeps them, and its frontier, all else alike, compiles one program fewer and lists
    no further sibling, though its backward still gathers the split vectors no product names. (A sibling
    asked of the kept plan was the plan itself, served by its compiled executable: no compile this counts.)"""
    from dew import _cache
    from dew._records import listed, record
    from dew.nn.kernels import generation
    from dew.telemetry.compiles import Compiles
    from dew.training.ahead import compile_ahead
    from dew.training.rungs import keep_rung

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    model = models.build("causal_transformer", vocab_size=VOCAB, **{**TINY_DECODER, "emb_features": 256},
                         remat="full", num_kv_heads=2)

    def planned(*, frontier: bool) -> tuple[dict, int]:
        trainer = Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0),
                          mesh=MeshSpec(fsdp=2).build(gpus("sm90", 2)),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD, tolerance=1.0)))
        with generation.chosen(layer_scan="plain"), Compiles(None) as compiles:
            plan = compile_ahead(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1), frontier=frontier).plan
        return record(plan, "plan"), compiles.count

    def siblings(plan: dict) -> list[dict]:
        at = (plan["split"], plan["remat"])
        return [probe for probe in listed(plan["frontier"], "frontier", read=record, what="probes")
                if probe.get("gathered") and (probe["split"], probe["remat"]) == at]

    planned(frontier=False)
    (path,) = tmp_path.glob("*.json")
    held = record(_cache.read_kept(path), "rung record")
    regathering, asked = planned(frontier=True)
    keep_rung(path, held["key"], {**record(held["rung"], "rung"), "gathered": True})
    keeping, kept = planned(frontier=True)
    assert not regathering.get("gathered") and len(siblings(regathering)) == 1, regathering["frontier"]
    assert keeping.get("gathered") and siblings(keeping) == [], keeping["frontier"]
    [own] = [probe for probe in listed(keeping["probes"], "probes", read=record, what="probes")
             if probe["fits"] and probe["split"] == keeping["split"]][-1:]
    assert record(own["weight_gathers"], "weight gathers")["backward"] > 0, own
    assert kept == asked - 1, (kept, asked)


@pytest.mark.mesh(devices=2)
def test_a_plan_keeping_its_gathered_weights_trains_as_the_plan_gathering_them_again(tmp_path, monkeypatch):
    """A run whose rung record keeps each layer's gathered compute weights for its backward (`Rung.gathered`,
    as the offline frontier lists it) states the choice in its plan, and over two CPU devices whose fsdp
    splits its weights, two updates train what the run gathering them again trains, by check 1 over drawn
    starts, that run in float64 the truth: the kept weights' products sum over the shards in an order the
    gathered products do not (row 14441). The program it ran keeps them: its backward gathers fewer of the
    weights than the regathering run's (`weight_gathers`), its state where that run's lies."""
    from dew import _cache
    from dew._records import record
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels import generation
    from dew.training.rungs import keep_rung

    corpus = token_files(tmp_path)
    # Each float32 run's program's weight gathers and its state's shardings, by whether it kept them.
    ran: dict[bool, tuple] = {}

    def trained(gathered: bool, seed):
        wide = x64()
        records = tmp_path / ("keeping" if gathered else "gathering")
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(records))

        def run():
            model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=2, num_heads=1,
                                      mlp_features=16, max_seq_len=8, remat=REMAT_POLICIES["full"],
                                      dtype=jnp.float64 if wide else jnp.float32)
            advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                       param_dtype="float64" if wide else None)
            trainer = Trainer(LMObjective(model, seq_len=8), optax.adam(1e-2), key=jax.random.key(int(seed)),
                              checkpoints=None, advanced=advanced)
            trainer.device_mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
            state = trainer.fit(windows(corpus, seq_len=8), steps=2, checkpoint_every=None,
                                checkpoint_final=False, eval_every=None)
            return trainer, state

        if gathered and not any(records.glob("*.json")):
            # The run's own record, written by the run gathering them again, then keeping them.
            run()
            (path,) = records.glob("*.json")
            held = record(_cache.read_kept(path), "rung record")
            keep_rung(path, held["key"], {**held["rung"], "gathered": True})
        trainer, state = run()
        assert bool(record(trainer.plan, "plan").get("gathered")) is gathered, trainer.plan
        if not wide:
            ran.setdefault(gathered, (weight_gathers(trainer.executable, step_weights(trainer.executable)),
                                      jax.tree.map(lambda leaf: leaf.sharding, state)))
        return state

    with generation.chosen(layer_scan="plain"):
        layouts_agree(trained, lambda seed: (np.int32(seed),), "two updates keeping the gathered weights",
                      layout=True, reference=False)
    (kept, kept_at), (again, again_at) = ran[True], ran[False]
    assert kept is not None and again is not None and kept["unknown"] == again["unknown"] == 0, (kept, again)
    assert kept["backward"] < again["backward"], (kept, again)
    assert kept_at == again_at


def test_a_jitted_callee_computes_under_the_steps_choice_to_keep_its_gathered_weights():
    """A jitted callee a step reaches computes under the step's choice to keep its gathered weights
    (`keeping_gathered`), which JAX keys its traces on (`dew._cache.GATHERED`): a callee whose result reads
    the choice returns each choice's result, called gathering them again, keeping them, then gathering them
    again, where a plain context variable left its first trace's result serving every call (14441's review,
    P1)."""
    from dew.nn.residuals import keeping_gathered, keeps_gathered

    @jax.jit
    def callee(x):
        return x * (2.0 if keeps_gathered() else 3.0)

    results = []
    for kept in (False, True, False):
        with keeping_gathered(kept):
            results.append(float(callee(jnp.ones(()))))
    assert results == [3.0, 2.0, 3.0]


@pytest.mark.parametrize("remat", ["dots", "full"])
def test_a_diffusion_blocks_remat_keeps_its_gathered_weights_where_the_step_keeps_them(remat):
    """A diffusion block rematerialized at either of its rungs (`dew.nn.dit.remat_block`) saves its gathered
    weight (`GATHERED_WEIGHTS`, a `[4, 4]` matrix) for its backward beside what its rung saves where the step
    keeps them (`keeping_gathered`), and only what its rung saves otherwise (14441's review: the diffusion
    remat named no gathered weight, so a step keeping them gathered its blocks' again)."""
    import flax.linen as nn
    from jax._src.ad_checkpoint import saved_residuals
    from jax.ad_checkpoint import checkpoint_name
    from jax.core import ShapedArray

    from dew.nn.dit import remat_block
    from dew.nn.residuals import GATHERED_WEIGHTS, keeping_gathered

    class Block(nn.Module):
        @nn.compact
        def __call__(self, x, train: bool = False):
            weight = self.param("kernel", nn.initializers.ones, (4, 4))
            whole = checkpoint_name(jnp.sin(weight), GATHERED_WEIGHTS)
            return jnp.tanh(x @ whole)

    block = remat_block(Block, remat)()
    x = jnp.ones((2, 4))
    # `train` positionally, as the diffusion backbones call their blocks (`remat_block`).
    train = False
    variables = block.init(jax.random.key(0), x, train)

    def loss(variables, x):
        return jnp.sum(block.apply(variables, x, train))

    def saved(*, on: bool) -> list[tuple[int, ...]]:
        with keeping_gathered(on):
            avals = [aval for aval, _ in saved_residuals(loss, variables, x)]
        assert all(isinstance(aval, ShapedArray) for aval in avals), avals
        return sorted(tuple(aval.shape) for aval in avals if isinstance(aval, ShapedArray))

    assert saved(on=True) == sorted([*saved(on=False), (4, 4)])
