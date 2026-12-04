"""A plan's release of a Muon step's joined Newton-Schulz stacks (`ns_group` 1) as its search orders it
against each rung's miss (`dew.training.planning.FitSearch.searched`, `Parting`, row 12463)."""

import functools

import jax
import numpy as np
import pytest
from test_plan import LONG_BATCH, free_until_placed, needs, one_device

from dew._records import JSON
from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.training import Trainer

MUON_ROW = 512
"""The tokens a row of `muon_long`'s holds."""


def muon_long(remat: str | None = None, **opts) -> Trainer:
    """A four-layer LM trained by Muon over one microbatch a step of eight rows of MUON_ROW tokens: narrow
    enough that its joined Newton-Schulz stacks hold far less than the activations its forward keeps for
    its backward (its attention's scores among them), which recomputing frees; recomputing as `remat` names
    where given."""
    recomputing = {} if remat is None else {"remat": REMAT_POLICIES[remat]}
    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=MUON_ROW, **recomputing)
    config = OptimConfig(optimizer=Muon(**opts), lr=1e-2)
    return one_device(Trainer(LMObjective(model, seq_len=MUON_ROW), config, key=jax.random.key(0), split=1))


MUON_SEQ = 32
"""Row length of `muon_lm`: two scanned runs of two layers over 32 tokens give eight square projection
stacks, whose joined Newton-Schulz holds the step's peak, so parting them frees it."""

STATED_SEQ = 48
"""Row length of the stated group's cell (`stated_needs`): rows long enough that a step grouping its
stacks by four holds its peak in its forward's activations, which recomputing frees, where at `MUON_SEQ`
its update's iteration holds it (XLA:CPU's exact dots widen the iteration's products to float32, pk post6's
`-individual_dot`)."""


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


@functools.cache
def muon_needs() -> tuple[int, JSON]:
    """The room the parting cell frees for the Muon step (`muon_lm`) before its state is placed
    (`free_until_placed`), and the parted step's remat: the bytes of the arguments the devices hold none of
    yet, which a fit plans its step beside before placing them, and half way from what the step needs beside
    what a device holds with its Newton-Schulz stacks parted (`ns_group` 1) to what it needs with them joined.
    Freed as `free` frees, without the arguments and never taken by them, no rung of that plan fitted and
    the placed devices' room passed the joined step: the fit searched its ladder again once placed (row
    8606: 129 s a cell). Measured once."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        joined = needs(monkeypatch, trainer := muon_lm(), lambda: fitted_once(trainer))
        parted = needs(monkeypatch, trainer := muon_lm(ns_group=1), lambda: fitted_once(trainer))
    assert parted < joined, (parted, joined)
    return (joined + parted) // 2 + trainer.plan["probes"][0]["argument"], trainer.plan["remat"]


def stated_needs() -> int:
    """The room the stated group's cell frees (`free_until_placed`), at `STATED_SEQ`: the arguments' bytes
    and half way from what the step grouping its stacks by four needs recomputing 'minimal', the first rung
    of that group's climb that frees anything, to what it needs at no recomputation."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        grouped = needs(monkeypatch, trainer := muon_lm(seq=STATED_SEQ, ns_group=4),
                        lambda: fitted_once(trainer))
        recomputing = needs(monkeypatch, trainer := muon_lm("minimal", seq=STATED_SEQ, ns_group=4),
                            lambda: fitted_once(trainer))
    assert recomputing < grouped, (recomputing, grouped)
    return (grouped + recomputing) // 2 + trainer.plan["probes"][0]["argument"]


@pytest.mark.shared_setup("muon_needs")
def test_a_muon_step_that_fits_only_with_its_stacks_parted_parts_them_before_recomputing(monkeypatch):
    """A Muon step whose joined Newton-Schulz stacks' copies leave it short of the devices' room, and which
    fits with them parted, its split fixed: its plan parts them, joining one at a time (`ns_group` 1, the
    climb's release after the narrow copies, `FitSearch.searched`), and recomputes nothing more, where it
    climbed the remat rungs (row 5889: the joined copies held 11.3 GB of a 4B step's peak for 82 ms a
    step)."""
    room, remat = muon_needs()
    free_until_placed(monkeypatch, room)
    planned = muon_lm()
    fitted_once(planned)
    assert planned.plan["ns_group"] == 1, planned.plan
    assert planned.plan["remat"] == remat, planned.plan


def test_a_muon_run_that_states_its_stacks_group_keeps_it(monkeypatch):
    """A Muon run that states its Newton-Schulz group keeps it in a room its own step fits only recomputing,
    where its stacks parted one at a time would fit too: the planner asks no step of it to join them one at a
    time (`FitSearch.searched`), recomputing instead (row 8696: in all of the room no release was ever asked,
    so a stated group overridden failed nothing)."""
    room = stated_needs()
    free_until_placed(monkeypatch, room)
    stated = muon_lm(seq=STATED_SEQ, ns_group=4)
    fitted_once(stated)
    groups = [probe["ns_group"] for probe in stated.plan["probes"]]
    assert stated.plan["ns_group"] is None and stated.plan["remat"] is not None, stated.plan
    assert groups and 1 not in groups, groups
