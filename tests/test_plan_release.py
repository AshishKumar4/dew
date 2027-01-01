"""A plan's release of a Muon step's joined Newton-Schulz stacks (`ns_group` 1) as its search orders it
against each rung's miss (`dew.training.planning.FitSearch.searched`, `Parting`, row 12463)."""


import jax
import numpy as np
from test_plan import LONG_BATCH, free_until_placed, needs, one_device

from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.training import Trainer

MUON_SEQ = 32
"""Row length of `muon_lm`: two scanned runs of two layers over 32 tokens give eight square projection
stacks, whose joined Newton-Schulz holds the step's peak, so parting them frees it."""


def muon_lm(remat: str | None = None, *, seq: int = MUON_SEQ, **opts) -> Trainer:
    """A four-layer hybrid LM (two scanned runs of two layers) trained by Muon over one microbatch a step
    of two rows of `seq` tokens: its runs' matrices of one shape are eight stacks its Newton-Schulz joins
    where `opts` states no group; recomputing as `remat` names where given."""
    model = CausalTransformer(
        vocab_size=64, emb_features=128, num_layers=4, num_heads=2, mlp_features=256,
        max_seq_len=seq,
        layer_types=("sliding_attention", "sliding_attention", "full_attention", "full_attention"),
        kinds={"sliding_attention": {"window": 4}},
        **({} if remat is None else {"remat": REMAT_POLICIES[remat]}))
    config = OptimConfig(optimizer=Muon(**opts), lr=1e-2)
    return one_device(Trainer(LMObjective(model, seq_len=seq), config, key=jax.random.key(0), split=1))


def fitted_once(trainer: Trainer) -> None:
    """`trainer` fit one step of two of LONG_BATCH's rows cut to its objective's length, its plan made as a
    fit makes it."""
    objective = trainer.objective
    assert isinstance(objective, LMObjective)
    rows = np.asarray(LONG_BATCH["text"][:2, :objective.seq_len + 1])
    trainer.fit(Pipeline(Memory({"text": rows})).repeat().batch(2), steps=1)


def tight_plan(monkeypatch, joined, lighter):
    """Place the state beside a step halfway between the two measured memory requirements."""
    def measured(trainer):
        return needs(monkeypatch, trainer, lambda: fitted_once(trainer))

    whole, reduced = measured(joined()), measured(lighter)
    assert reduced < whole
    free_until_placed(monkeypatch, (whole + reduced) // 2 + lighter.plan["probes"][0]["argument"])
    trainer = joined()
    fitted_once(trainer)
    return trainer.plan


def test_a_muon_step_that_fits_only_with_its_stacks_parted_parts_them_before_recomputing(monkeypatch):
    """A start whose miss peaks in its joined Newton-Schulz asks its stacks parted on its second compile, as
    many joined at a time as cover its miss, before any jump, place of least memory or recomputation, its
    narrow copies and XLA effort kept (`FitSearch.peaks_in_update`, row 19914), and fits there."""
    parted = muon_lm(ns_group=1)
    plan = tight_plan(monkeypatch, muon_lm, parted)
    assert plan["ns_group"] is not None and plan["remat"] == parted.plan["remat"], plan
    first, second = plan["probes"][:2]
    assert (first["ns_group"], first["fits"]) == (None, False), plan["probes"]
    assert second["ns_group"] is not None and second["fits"], plan["probes"]
    kept = ("remat", "head_tile", "narrow", "xla_defaults")
    assert [second[name] for name in kept] == [first[name] for name in kept], plan["probes"]
