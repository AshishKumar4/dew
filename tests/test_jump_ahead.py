"""A tight start's second compile at the place its whole schedule reads as fitting (`FitSearch.jumped`), on a
compile-only H100, whose compile states the live intervals of its buffers
(`dew.training.live_buffers.live_intervals`; a CPU's states none)."""

import dataclasses
import functools

import jax
import numpy as np
import optax
import pytest
from test_compile_ahead import gpus

from dew._records import record
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer

SEQ, ROWS, VOCAB, ROOMY = 512, 32, 32768, 2**36
TEXT = {"text": (np.arange(ROWS * (SEQ + 1)).reshape(ROWS, SEQ + 1) * 7 % VOCAB).astype(np.int32)}
"""A batch whose whole logits (16384 tokens by 32768 columns, 2 GiB) and whose four layers' activations each
weigh far more than the decoder's weights: a tile of the logits (a fused head's 4096 tokens at a time) frees
most of them, and the remat its layers' share."""


class Sourced(CausalTransformer):
    """A user's decoder whose configuration carries a list of its own (a custom Flax module's field, which
    Dew settles none of): it compares by equality and holds no hash (train 1569 F3)."""

    sources: list[str] = dataclasses.field(default_factory=lambda: ["corpus"])


def decoder(limit: int, remat: str | None = None, tiled: bool = False, looped: bool = False) -> Trainer:
    """The decoder (`Sourced`) on a compile-only H100 whose allocator holds `limit` bytes, its step whole,
    recomputing as its model's `remat` states, its head tiled where `tiled`; where `looped`, its middle
    layers looped twice, the loss weighing each pass's exit alike (`pass_weights="mean"`)."""
    from dew.nn.backbones.decoder_stack import Loop

    model = Sourced(vocab_size=VOCAB, emb_features=128, num_layers=4, num_heads=2, mlp_features=512,
                    max_seq_len=SEQ, **({} if remat is None else {"remat": remat}),
                    **({"loop": Loop(2, layers=(1, 3))} if looped else {}))
    objective = LMObjective(model, seq_len=SEQ, **({"pass_weights": "mean"} if looped else {}))
    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=1)
    if tiled:
        trainer.objective.tile_head()
    return trainer


def searched(trainer: Trainer) -> dict:
    """The plan `trainer`'s step compiled ahead settles (`compile_ahead`)."""
    from dew.training.ahead import compile_ahead

    return record(compile_ahead(trainer, TEXT).plan, "plan")


@functools.cache
def need(remat: str | None, tiled: bool = False, looped: bool = False) -> int:
    """What the step needs at `remat`, its head tiled where `tiled`, its layers looped where `looped`: a
    room past all less the headroom its first compile left there."""
    return ROOMY - searched(decoder(ROOMY, remat, tiled, looped))["probes"][0]["headroom"]


@pytest.mark.parametrize(("remat", "tiled"), [("minimal", False), ("minimal", True)],
                         ids=["remat", "remat-and-tile"])
def test_a_tight_start_compiles_second_a_place_that_fits(tmp_path, monkeypatch, remat, tiled):
    """The decoder started without recomputation, its head whole, on an H100 whose allocator holds what
    its step needs at `remat` (its head tiled where `tiled`): its second compile is the place the start's
    whole schedule reads as fitting, and that place fits (the owner's 2026-11-26 ruling: the fitting place
    in the second compile; a GH200's 4B start asked 13). Where the remat at the whole head and the fused
    tile alone miss, the place priced to clear the shortfall most among those of one recomputation fits:
    the unfused tile, whose route holds a tile where the fused one holds a chunk (#5015). Its places are
    told into classes by equality: the decoder's own list holds no hash (train 1569 F3)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    with pytest.raises(TypeError):
        hash(decoder(ROOMY).objective.model)
    room = need(remat, tiled)
    assert need(None) > room
    if tiled:
        assert need(remat) > room and need(None, tiled=True) > room, (need(remat), need(None, tiled=True))
    plan = searched(decoder(room))
    probes = plan["probes"]
    assert [probe["fits"] for probe in probes] == [False, True], (probes, plan.get("jump"))


def test_a_looped_decoder_reading_its_passes_apart_compiles_no_fused_head(tmp_path, monkeypatch):
    """A looped decoder whose loss weighs each pass's exit (`pass_weights="mean"`) scores its tiled head
    unfused, the only route that loss takes: on an H100 whose allocator holds halfway between what its step
    needs whole and tiled, its second compile fits and states no fused head. A quote of the fused chunk it
    never runs still reads the tile as fitting there, and records that compile as a fused head's (train
    1387's P2)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    room = (need(None, tiled=True, looped=True) + need(None, looped=True)) // 2
    probes = searched(decoder(room, looped=True))["probes"]
    assert [probe["fits"] for probe in probes] == [False, True], probes
    assert not probes[1]["head_fused"], probes[1]
