"""A tight start's second compile at the place its whole schedule reads as fitting (`FitSearch.jumped`), on a
compile-only H100, whose compile states the live intervals of its buffers
(`dew.training.live_buffers.Assignment.intervals`; a CPU's states none)."""

import contextlib
import dataclasses
import json
import threading
import time
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from test_compile_ahead import gpus, need_ahead

from dew._records import record
from dew.data.pipeline import DeviceStep
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.telemetry.compiles import BACKEND, EVENTS, Compiles
from dew.training import MeshSpec, Trainer
from dew.training.planning import PlanRefused

SEQ, ROWS, VOCAB, ROOMY = 512, 32, 32768, 2**36
TEXT = {"text": (np.arange(ROWS * (SEQ + 1)).reshape(ROWS, SEQ + 1) * 7 % VOCAB).astype(np.int32)}
"""A batch whose whole logits (16384 tokens by 32768 columns, 2 GiB) and whose four layers' activations each
weigh far more than the decoder's weights: a tile of the logits (a fused head's 4096 tokens at a time) frees
most of them, and the remat its layers' share."""


class Sourced(CausalTransformer):
    """A user's decoder whose configuration carries a list of its own (a custom Flax module's field, which
    Dew settles none of): it compares by equality and holds no hash (train 1569 F3)."""

    sources: list[str] = dataclasses.field(default_factory=lambda: ["corpus"])


class Untiled(LMObjective):
    """A language model's objective whose head the fit ladder neither tiles nor unfuses, as an objective
    with no such head (a decision run's, `Objective.tile_head`): its ladder at a stated remat and split is its
    start and that start's twins, without its copies or at other options."""

    def tile_head(self, tile: tuple[int, int] | None = None) -> str | None:
        return None

    def unfuse_head(self) -> str | None:
        return None


def test_a_flax_modules_class_states_its_identity_whatever_flax_wraps_its_annotations_in():
    """A user's Flax module whose field's hint is a generic alias (`Sourced.sources: list[str]`) states the
    same identity for equal configurations on Python 3.14 as on 3.12. Flax wraps each callable its class
    holds (`wrap_method_once`), on 3.14 the compiler's scope of its annotations (`__annotate_func__`) among
    them, which reads as that scope, the class's machinery (`dew._sources.members`): read as a provider of
    the user's, its closure's class namespace was stated, whose annotations' cache holds the `list[str]` no
    identity states, so no step of the module kept a rung record on 3.14."""
    from dew._stated import stated

    def made() -> Sourced:
        return Sourced(vocab_size=VOCAB, emb_features=128, num_layers=4, num_heads=2, mlp_features=512,
                       max_seq_len=SEQ)

    assert stated(made(), "a user's module") == stated(made(), "a user's module")


def decoder(limit: int, remat: str | None = None, tiled: bool = False, split: int | str = 1) -> Trainer:
    model = Sourced(vocab_size=VOCAB, emb_features=128, num_layers=4, num_heads=2, mlp_features=512,
                    max_seq_len=SEQ, **({} if remat is None else {"remat": remat}))
    trainer = Trainer(LMObjective(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=split)
    if tiled:
        trainer.objective.tile_head()
    return trainer


def test_a_tight_start_compiles_second_a_place_that_fits(tmp_path, monkeypatch):
    """An unhashable decoder on a device that holds its step only with its head tiled and recomputing (a fused
    tile's at 'minimal' calibrates the room): the first jump, priced off the start's whole schedule, fits."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    with pytest.raises(TypeError):
        hash(decoder(ROOMY).objective.model)
    room = need_ahead(decoder(ROOMY, "minimal", tiled=True), TEXT)
    plan = planned(decoder(room), TEXT)
    probes = plan["probes"]
    assert [probe["fits"] for probe in probes] == [False, True], (probes, plan.get("jump"))
    # The jump's place is the ladder's own: a keep spent from its forecast quote can cost a place its fit
    # (row 15751), so a jump keeps nothing beside the place's saves.
    jump = plan["jump"]
    assert "kept" not in jump and jump["rung"]["remat"] in (*REMAT_POLICIES, None), jump


def test_a_tight_start_tiles_its_head_fused_before_it_tiles_the_heads_gradient_apart(tmp_path, monkeypatch):
    """A tight start whose device holds its step with its head tiled, fused or its gradient taken apart in the
    backward, recomputing nothing: its jump takes the fused tile, where the widest clearance took the unfused
    one, which frees a little more and walks the head's gradient a chunk at a time in the backward (an H100
    MoE step's 180 chunks, about 98 ms a step, for 0.12 GB)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    unfused = decoder(ROOMY, tiled=True)
    unfused.objective.unfuse_head()
    whole, fused, apart = (need_ahead(trainer, TEXT)
                           for trainer in (decoder(ROOMY), decoder(ROOMY, tiled=True), unfused))
    # Each tile holds the step where the whole head does not, the one apart in no more room.
    assert apart <= fused < whole, (whole, fused, apart)
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plans"))
    plan = planned(decoder((fused + whole) // 2), TEXT)
    assert plan["head_fused"] and plan["head_tile"] is not None, (whole, fused, apart, plan["probes"])


def test_a_tight_start_keeps_its_compute_copies_where_a_head_route_with_them_clears_its_miss(
        tmp_path, monkeypatch):
    """A bf16 decoder over fp32 parameters a little short with its whole head and its compute copies, where
    its head tiled with them clears the miss: its jump keeps the copies, where its copy-free places, read
    first in the ladder, took a tile without them (an H100 MoE step's 1.18 GB miss dropped its copies and
    fused head both, about 18 ms a step for the copies)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))

    def narrow(limit: int) -> Trainer:
        model = Sourced(vocab_size=VOCAB, emb_features=128, num_layers=4, num_heads=2, mlp_features=512,
                        max_seq_len=SEQ, dtype="bfloat16")
        return Trainer(LMObjective(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                       mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=1)

    whole = need_ahead(narrow(ROOMY), TEXT)
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plans"))
    plan = planned(narrow(whole - 2**26), TEXT)
    assert not plan["probes"][0]["fits"] and plan["probes"][0]["narrow"], plan["probes"]
    assert plan["narrow"] and plan["head_tile"] is not None, plan["probes"]


def test_a_stated_start_whose_copies_free_nothing_at_its_peak_asks_their_release_last(tmp_path, monkeypatch):
    """A bf16 decoder over fp32 parameters stating its remat ('full') and split (one microbatch), its head
    untiled (`Untiled`), a decision run's, short with its compute copies: its update's casts are none of its
    peak, so its schedule prices their release at nothing, its casts holding the bank again (`released`), a
    model no compile of the release measured. Neither its nearest place nor its climb asks the copy-free twin
    first: the search asks its options (XLA's defaults) with the copies, then the release, last, before it
    refuses (a cold 4B decision run on an H100 compiled the twin and the twin at XLA's defaults first, each
    0.72 GiB short to the start's 0.70; row 20352: a release the schedule prices at nothing is deferred). One
    short by more than the copies could free, all they hold and as much again, asks no release at all (row
    20727). An fp32 decoder's step holds no copies: its copy-free form is its own program, which no jump nor
    climb asks again (row 14129)."""

    def stated(limit: int, dtype: str) -> Trainer:
        model = CausalTransformer(vocab_size=256, emb_features=64, num_layers=2, num_heads=2,
                                  mlp_features=128, max_seq_len=SEQ, dtype=dtype)
        return Trainer(Untiled(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                       mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=1, remat="full")

    def need(dtype: str) -> int:
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / f"needs-{dtype}"))
        return need_ahead(stated(ROOMY, dtype), HEAVY_TEXT)

    def asked(dtype: str, limit: int) -> tuple[list[tuple[bool, bool, bool]], int]:
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / f"plan-{dtype}-{limit}"))
        with Compiles("step") as built, pytest.raises(PlanRefused) as refused:
            planned(stated(limit, dtype), HEAVY_TEXT)
        # The split, head and rematerialization are fixed. Only changing the
        # copies changes the trace, even for a user objective with no cache key.
        traces = sum(program.kind == "traced" for program in built.programs)
        assert traces == len({probe.rung["narrow"] for probe in refused.value.probes})
        return [(probe.fits, probe.rung["narrow"], probe.rung["xla_defaults"])
                for probe in refused.value.probes], refused.value.probes[0].copies

    needed = need("bfloat16")
    far, freed = asked("bfloat16", needed * 3 // 4)
    assert 0 < freed < needed // 4 and all(narrow for _, narrow, _ in far), (far, freed, needed)
    # Short by less than the bound and by more than the release frees, which measures half of it.
    copied, _ = asked("bfloat16", needed - freed * 3 // 4)
    whole, _ = asked("float32", need("float32") * 3 // 4)
    assert copied[0] == (False, True, False) and copied[-1][1] is False, copied
    assert (False, True, True) in copied[1:-1] and all(narrow for _, narrow, _ in copied[:-1]), copied
    assert whole[0] == (False, True, False) and all(narrow for _, narrow, _ in whole), whole


WIDE = 8192
"""The scores a device-side preparation sorts for each token (`Scored`): its temporaries, the batch's tokens
by `WIDE` columns in float32 sorted, dwarf a tiny decoder's state and its step's temporaries."""


class Scored(DeviceStep):
    """A batch's preparation on its devices holding wide temporaries: each token's `WIDE` scores sorted, its
    tokens kept where the best of them is in range, as every one is (a sine's), as a device-side filter's."""

    def __call__(self, batch):
        text = batch["text"]
        scores = jnp.sin(text[..., None].astype(jnp.float32) * jnp.arange(WIDE, dtype=jnp.float32))
        return {**batch, "text": jnp.where(jnp.sort(scores, axis=-1)[..., -1] > 2, 0, text)}


def test_a_preparation_short_by_less_than_its_copies_bank_trains_without_them(tmp_path, monkeypatch):
    """A bf16 decoder over fp32 parameters at two microbatches recomputing everything, its batch prepared on
    its devices apart (`Scored`), on a device between its preparation's measured needs with its compute
    copies and without them: its step fits either way and its preparation misses by less than the bank the
    copies hold beside it (`role_memory`), which their release frees whole (`FitSearch.banked`): the search
    asks the release and trains without them (row 20352: the step's live set, holding no update casts,
    priced the release at nothing for the preparation's miss, and the search never asked it)."""
    from dew.nn.kernels.generation import chosen

    def prepared(limit: int) -> Trainer:
        model = CausalTransformer(vocab_size=256, emb_features=64, num_layers=2, num_heads=2,
                                  mlp_features=128, max_seq_len=SEQ, dtype="bfloat16")
        trainer = Trainer(LMObjective(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                          mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=2, remat="full")
        trainer.phase_passes.read(((Scored(),),))
        return trainer

    def needs(copies: str) -> dict[str, int]:
        # The step's and its preparation's needs on a roomy device, as their admissions read them: the limit
        # less each one's room.
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / f"needs-{copies}"))
        trainer = prepared(ROOMY)
        with chosen(narrow_copies=copies):
            (probe, *_) = planned(trainer, HEAVY_TEXT)["probes"]
        limit = trainer.plan["pool"]["limit"]
        return {"step": limit - probe["headroom"], "prepare": limit - probe["prepare"]}

    kept, released = needs("on"), needs("off")
    assert released["prepare"] < kept["prepare"], (kept, released)
    room = (kept["prepare"] + released["prepare"]) // 2
    assert max(kept["step"], released["step"]) < room, (kept, released)
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plan"))
    plan = planned(prepared(room), HEAVY_TEXT)
    probes = [(probe["fits"], probe["narrow"]) for probe in plan["probes"]]
    assert probes[0] == (False, True) and probes[-1] == (True, False) and not plan["narrow"], probes


def test_a_jump_priced_to_fit_at_more_microbatches_asks_no_fewer_past_its_fit(tmp_path, monkeypatch):
    """A start whose schedule reads its jump's place as fitting first at two microbatches or more, which fits
    there, compiles no coarser split of that place past its fit that the jump's pricing read short (a 4B
    loop's search checked its fitting place at one microbatch, short by 55 GB, after it fit at two); one it
    priced none at (a head tile's at a split no step traced) its walk may ask."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    # Short of its step at one row a microbatch by 4 MiB, past what XLA's memory-aware schedule saves on the
    # tighter device itself (655,104 bytes here): its schedule reads the place without copies there.
    room = need_ahead(decoder(ROOMY, split=32), TEXT) - 2**22
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plan"))
    plan = planned(decoder(room, split="auto"), TEXT)
    jump = plan["jump"]
    fields = ("remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    asked = [(probe["split"], probe["fits"], tuple(json.dumps(probe.get(name)) for name in fields))
             for probe in plan["probes"]]
    place = tuple(json.dumps(jump["rung"].get(name)) for name in fields)
    assert jump["split"] > 1 and (jump["split"], True, place) in asked, (jump, asked)
    # The pricing read the place short at a finer split (one row a microbatch, where the start was measured
    # short), and the walk asked it at none of those.
    short = [split for split, _, rung in asked if rung == place and split in jump["short_at"]]
    assert jump["short_at"] and not short, (jump, asked)


def test_a_start_no_place_fits_asks_the_place_priced_nearest_once_and_refuses(tmp_path, monkeypatch):
    """A tight start whose whole schedule, or a missed jump's, prices every place of its ladder and reads none
    as fitting at any split asks the place priced nearest clearing its shortfall once, its narrow copies as
    the start holds them, then that place at other options, which no schedule prices, and refuses where both
    miss, naming them (`refused_at_closest`), where a refusal on the price alone would refuse whenever the
    price erred, and the climb compiled every rung one after another (row 19633; row 16533: a large MoE step
    far past its devices' memory compiled every rung of its ladder for hours before it refused). A device
    holds the decoder's arguments and not one tile of its logits. A tiny decoder over two devices, which
    compile at XLA's effort O1, its split the search's, its devices holding half the temporaries of its least
    place (recomputing everything, a row a microbatch): the closest place is asked once at the split it was
    priced at, and once at each other options setting (row 19658: its walk compiled its further splits)."""

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "one"))
    with pytest.raises(PlanRefused) as refused:
        planned(decoder(2**28), TEXT)
    refused_at_closest(refused.value)

    def tiny(limit: int, remat: str | None = None, split: int | str = "auto") -> Trainer:
        model = CausalTransformer(vocab_size=256, emb_features=64, num_layers=2, num_heads=2,
                                  mlp_features=128, max_seq_len=SEQ,
                                  **({} if remat is None else {"remat": REMAT_POLICIES[remat]}))
        return Trainer(LMObjective(model, seq_len=SEQ, head_tile="whole"), optax.sgd(1e-2),
                       key=jax.random.key(0), mesh=MeshSpec(fsdp=2).build(gpus("sm90", 2, limit=limit)),
                       split=split)

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "least"))
    least = tiny(ROOMY, "full", len(HEAVY_TEXT["text"]) // 2)
    need = need_ahead(least, HEAVY_TEXT)
    held = least.plan["probes"][0]["argument"]
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "auto"))
    with pytest.raises(PlanRefused) as auto:
        planned(tiny((need + held) // 2), HEAVY_TEXT)
    assert auto.value.probes[0].rung.get("pipelined"), auto.value.probes
    refused_at_closest(auto.value)


def refused_at_closest(refused) -> None:
    """`refused` (`PlanRefused`) asked last the place its jump priced nearest fitting where none cleared
    (`Jump.closest`), its narrow copies as the start held them, then without them where they could free what
    it missed by (`Probe.copies`), then that place at each other options setting the ladder holds
    (`Jump.defaults`, XLA's default effort among them), each at the split it was priced at alone (row 19658),
    and no compile fit; its jump records the miss. Its second compile is a jump's place at the start's
    options, an effort change only past a jump's miss (row 19657: the start at XLA's default effort)."""
    asked, jump = refused.probes, refused.jump
    assert jump["closest"] and "missed_by" in jump and not any(probe.fits for probe in asked), (asked, jump)
    # The start's copy-free twin, where its schedule priced their release at nothing, asked after them, last,
    # before the search refuses (`FitSearch.unproven`, row 20352).
    asked = asked[:-1] if asked[-1].rung == {**asked[0].rung, "narrow": False} else asked
    assert all(asked[1].rung.get(key) == asked[0].rung.get(key)
               for key in ("pipelined", "xla_defaults")), asked
    twins = jump.get("defaults", [])
    last = asked[[probe.rung for probe in asked].index(jump["rung"]):]
    closest = last[0]
    assert closest.rung["narrow"] == asked[0].rung["narrow"], (asked, jump)
    released = [{**closest.rung, "narrow": False}] if -closest.headroom <= closest.copies else []
    assert [probe.rung for probe in last[1:]] == [*released, *twins], (asked, jump)
    assert not any(twin.get("pipelined") for twin in twins[:1]), (asked, jump)
    assert {probe.split for probe in last} == {jump["split"]}, (asked, jump)


HEAVY_TEXT = {"text": (np.arange(8 * (SEQ + 1)).reshape(8, SEQ + 1) * 7 % 256).astype(np.int32)}
"""A batch of eight rows over a vocabulary of 256: its logits and activations light beside a wide block's
weights, as a 9B's step's are beside its block (the regime where a jump's place clears little), yet enough
that a place past 'minimal' clears its block's gathered copy below 'minimal''s own step (at four rows, with
the kernel gradients' fp32 products formed in their launch, 'minimal' stepped below every gathered one)."""


def looped_decoder(limit: int, policy=None, *, heavy: bool = False, gathered: bool = False,
                   split: int | str = 1) -> tuple[Trainer, dict]:
    """A twice-looped block on two compile-only H100s. In the heavy variant weights dominate."""
    from dew.nn.backbones.decoder_stack import Loop

    shape = ({"vocab_size": 256, "emb_features": 1024, "num_heads": 8, "mlp_features": 8192} if heavy
             else {"vocab_size": VOCAB, "emb_features": 128, "num_heads": 2, "mlp_features": 512})
    model = Sourced(num_layers=4, max_seq_len=SEQ, loop=Loop(2, layers=(1, 3), gathered=gathered), **shape)
    model = model if policy is None else model.with_remat(policy)
    # Its head named whole, as its rooms were sized: a cold search starts a head the template takes at its
    # tile (`memory.tiled_start`), which holds less than these loops' tight starts are measured against.
    objective = LMObjective(model, seq_len=SEQ, pass_weights="mean", head_tile="whole")
    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2).build(gpus("sm90", 2, limit=limit)), split=split)
    return trainer, HEAVY_TEXT if heavy else TEXT


def planned(trainer: Trainer, batch: dict) -> dict:
    """The plan `trainer`'s step on `batch` compiled ahead settles (`compile_ahead`)."""
    from dew.training.ahead import compile_ahead

    return record(compile_ahead(trainer, batch).plan, "plan")


def reducing(trainer: Trainer, batch: dict):
    """The pre-placement search, plus the reductions its actual executable runs."""
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training.ahead import _targeted, step_batch

    compiler = trainer._compiler
    with _targeted(trainer, batch, what="step", platforms=(frozenset({"gpu"}),)) as target:
        start = target.start
        compiler.planned_unplaced(trainer._stepping(), start.abstract, step_batch(trainer, batch),
                                  start.unplaced(trainer.device_mesh), start.placed_variables)
        held = compiler._unplaced
        assert held is not None
        ops = hlo_instructions(held.planned.executable)
        return held, sum(bool({"all-reduce", "reduce-scatter"} & {op.op, *op.fused}) for op in ops.values())


def test_a_layout_tried_after_a_refused_one_compiles_none_of_what_it_frees_too_little_for(tmp_path,
                                                                                          monkeypatch):
    """A start whose devices hold no plan of its step tries it under another layout, which holds less on each
    device (`dew.training.streaming`): that layout's search reads what the first measured to miss by more than
    it can free, compiling none of it, and one that frees enough reads none of it (row 20727: a 4B run's
    second search compiled again a start that missed by 390 GiB, 17 GiB moved)."""
    from dew.training.ahead import _targeted, step_batch
    from dew.training.planning import Rung
    from dew.training.refused import carried

    def small(limit: int, remat: str) -> Trainer:
        model = CausalTransformer(vocab_size=256, emb_features=64, num_layers=2, num_heads=2,
                                  mlp_features=128, max_seq_len=SEQ)
        return Trainer(Untiled(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                       mesh=MeshSpec().build(gpus("sm90", limit=limit)), split=1, remat=remat)

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    trainer = small(need_ahead(small(ROOMY, "full"), HEAVY_TEXT) * 3 // 4, "auto")
    compiler, begun = trainer._compiler, Rung.of(trainer.objective, xla_defaults=False, narrow=True)
    with _targeted(trainer, HEAVY_TEXT, what="step", platforms=(frozenset({"gpu"}),)) as target:
        start = target.start

        def searched(compiler, directory: str) -> tuple[int, PlanRefused]:
            monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / directory))
            begun.put(trainer.objective)
            rows = step_batch(trainer, HEAVY_TEXT)
            with Compiles("step") as compiles:
                compiler.planned_unplaced(trainer._stepping(), start.abstract, rows,
                                          start.unplaced(trainer.device_mesh), start.placed_variables)
            refused = compiler.refused_unplaced
            assert refused is not None
            return compiles.count, refused

        built, first = searched(compiler, "first")
        again, second = searched(compiler.anew(1), "second")
    assert built and not again, (built, again)
    assert [(probe.split, probe.rung) for probe in second.probes] == [
        (probe.split, probe.rung) for probe in first.probes]
    assert carried(first, ROOMY) == {}


def read(plan: dict) -> list[tuple[bool, bool]]:
    """Each compile of `plan`'s search: whether it fit, and whether it read the looped block gathered."""
    return [(probe["fits"], probe.get("loop_gathered", False)) for probe in plan["probes"]]


PLACES = ("all_but_recurrence_memory", "minimal_with_context_mixer_normed_delta_proj_scan_and_conv",
          "minimal_with_context_delta_proj_scan_and_conv", "save_dot_except_mlpwi", "full")
"""The places of the decoder ladder (`dew.nn.backbones.decoder_block.DECODER_REMAT`) whose steps this
attention decoder tells apart, beside 'minimal''s, which
test_a_tight_looped_start_reads_its_block_gathered_at_its_jump_where_the_place_holds_it searches roomy, and
its own, which test_a_looped_walk_stepping_down_to_room_for_its_gathered_copy_asks_it_gathered_first does: the
ladder's other places differ from these only in a scan, a conv or a delta rule's projections, none of which
this decoder runs, so each compiles one of these steps."""


@pytest.mark.parametrize("policy", PLACES)
def test_a_roomy_looped_start_reads_its_block_gathered_within_two_compiles(tmp_path, monkeypatch, policy):
    """Each layer reduces its gradient once when the gathered block fits beside the initial plan."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    plan = planned(*looped_decoder(ROOMY, REMAT_POLICIES[policy]))
    assert read(plan) == [(True, False), (True, True)] and plan.get("loop_gathered") is True, plan


def test_a_resume_whose_rung_records_no_gathered_read_asks_its_block_gathered(tmp_path, monkeypatch):
    """A resume at a rung that records no gathered read of its looped block (a checkpoint's from before the
    read was recorded, `Rung.loop_gathered`) asks the block gathered beside it where it fits, as a cold start
    does: the same step, its gradient reduced once a layer (row 17557: a resume never asked it, and every
    pass of the resumed run reduced its block's gradient alone)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "first"))
    roomy, _ = reducing(*looped_decoder(ROOMY))
    rung = roomy.planned.rung
    assert rung.get("loop_gathered") is True, rung
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "resumed"))
    resume, text = looped_decoder(ROOMY)
    resume._compiler.resume_rung({name: value for name, value in rung.items() if name != "loop_gathered"})
    continued, _ = reducing(resume, text)
    probes, _ = continued.probes()
    assert [probe.get("loop_gathered", False) for probe in probes] == [False, True], probes


def test_a_plan_reading_its_block_gathered_runs_the_program_a_run_stating_it_runs(tmp_path, monkeypatch):
    """Place the last fitting probe of the selected rung, even when both layouts fitted. Read at XLA's
    default effort, which the run states (`memory.EFFORT`): the snug room, a sharded fit's peak and an eighth
    of the block past it, is sized against that effort's schedules, where the gathered copy's priced rise
    is past it."""
    from jax._src import config

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    with config.optimization_level("O0"):
        _plan_reading_its_block_gathered()


def _plan_reading_its_block_gathered() -> None:
    """`test_a_plan_reading_its_block_gathered_runs_the_program_a_run_stating_it_runs`'s plans."""
    trainer, batch = looped_decoder(ROOMY)
    roomy, chosen = reducing(trainer, batch)
    probes, winner = roomy.probes()
    sharded, gathered = probes
    assert winner == 1 and gathered.get("loop_gathered") and not sharded.get("loop_gathered")
    shapes = jax.eval_shape(trainer.objective.model.init, jax.random.key(0), np.ones((1, SEQ), np.int32))
    block = sum(leaf.size * leaf.dtype.itemsize for name in ("layers_1", "layers_2")
                for leaf in jax.tree.leaves(shapes["params"][name]))
    room = ROOMY - sharded["headroom"] + block // 8
    snug, kept = reducing(*looped_decoder(room))
    roomy.keep()
    warm, stated = reducing(*looped_decoder(ROOMY))
    assert read(record(warm.compiled.plan, "plan")) == [(True, True)]
    resume, text = looped_decoder(ROOMY)
    resume._compiler.resume_rung(roomy.planned.rung)
    continued, resumed = reducing(resume, text)
    assert continued.probes()[0][0].get("loop_gathered")
    # A later gathered sibling must not supply headroom to the sharded plan.
    small = record(snug.compiled.plan, "plan")
    assert read(small) == [(True, False)] and "loop_gathered" not in small
    replay = dataclasses.replace(snug.compiled, plan={**small, "probes": [*small["probes"], *probes]})
    assert snug._replace(compiled=replay).probes()[1] == 1
    _, explicit = reducing(*looped_decoder(ROOMY, gathered=True))
    assert chosen == stated == resumed == explicit < kept, (chosen, stated, resumed, explicit, kept)


def test_a_tight_looped_start_compiles_its_jump_gathered_only_where_the_place_holds_the_copy(
        tmp_path, monkeypatch):
    """A heavy loop's quote selects the first jump. Only a measured fit can win. Its passes traced apart
    (`layer_scan='plain'`), where a pass's weights gathered again each pass leave the room a gathered copy
    clears; the copy's rise is read off a scanned run's buffers as off its layers' own."""
    from dew.nn.kernels import generation
    from dew.training.memory import Held, LiveProfile, gathered_rise

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    with generation.chosen(layer_scan="plain"):
        _tight_looped_start()
    phases = ((1000, "jvp(f)/head", 0), (300, "jvp(f)/layers_1", 3), (300, "transpose(jvp(f))/layers_1", 6))
    for run in ("layers_1", "layers_1_2"):
        profile = LiveProfile(tuple(Held(size, f"jit(f)/{scope.replace('layers_1', run)}", (), scaled=False,
                                         residual=False, trace=0, start=start, end=start + 2, buffer=index,
                                         storage=index)
                                    for index, (size, scope, start) in enumerate(phases)))
        assert [gathered_rise(profile, span, copied, 200) for span, copied in (
            ((1, 2), 500), ((1, 2), 900), ((5, 6), 900))] == [0, 400, 1100], run
        assert gathered_rise(LiveProfile(profile.held[:2]), (1, 2), 500, 200) == 200, run
    # A periodic run past the block names its period's layers from its own first: none of them the block's.
    profile = LiveProfile(tuple(Held(size, f"jit(f)/{scope.replace('layers_1', 'layers_2_9/layers_0')}", (),
                                     scaled=False, residual=False, trace=0, start=start, end=start + 2,
                                     buffer=index, storage=index)
                                for index, (size, scope, start) in enumerate(phases)))
    assert gathered_rise(profile, (0, 2), 900, 200) == 1100


def _tight_looped_start():
    """`test_a_tight_looped_start_compiles_its_jump_gathered_only_where_the_place_holds_the_copy`'s plans."""
    minimal = planned(*looped_decoder(ROOMY, REMAT_POLICIES["minimal"], heavy=True))
    room = ROOMY - minimal["probes"][0]["headroom"]
    trainer, batch = looped_decoder(room, heavy=True)
    plan = planned(trainer, batch)
    jump = plan["jump"].get("missed", plan["jump"])
    # The start missed at XLA's effort, then the jump at it (row 19657: an effort change only past its miss).
    start, placed = read(plan)[:2]
    frees = jump["freed"] + (jump["copy"] if placed[1] else 0)
    assert start == (False, False) and jump["jumped"]
    assert plan["probes"][0].get("pipelined") and plan["probes"][1].get("pipelined"), plan["probes"]
    assert jump["rung"].get("loop_gathered", False) == placed[1]
    assert placed[0] == ("missed_by" not in jump), jump
    if not placed[0]:
        assert jump["missed_by"] == -plan["probes"][1]["headroom"]
    fields = jump["rung"].keys() | {"split", "gathered", "loop_gathered"}
    assert any(probe["fits"] and all(probe.get(k) == plan.get(k) for k in fields)
               for probe in plan["probes"])
    assert jump["copy"] is not None and placed[1] == (frees - jump["short"] >= jump["copy"]), jump
    climbed = planned(*looped_decoder(room - 180 * 2 ** 20, heavy=True))
    asked = read(climbed)[-1]
    assert asked[1] and climbed.get("loop_gathered", False) is asked[0], read(climbed)


def test_a_looped_adapters_gathered_copy_prices_the_frozen_base_its_passes_gather(tmp_path, monkeypatch):
    """The fully sharded frozen base is gathered even when its trained low-rank factors need no sharding."""
    import jax.numpy as jnp

    from dew.lora import LoRA
    from dew.nn.backbones.decoder_stack import Loop

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    # The looped decoder as a plain one (`looped_decoder`'s holds a list, which an adapter's planning hashes).
    model = CausalTransformer(vocab_size=VOCAB, emb_features=128, num_heads=2, mlp_features=512, num_layers=4,
                              max_seq_len=SEQ, loop=Loop(2, layers=(1, 3)))
    variables = model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))
    adapter = LoRA(rank=2, modules=("q_proj", "up_proj")).apply(model, variables, key=1)
    objective = LMObjective(adapter.model, seq_len=SEQ, pass_weights="mean", variables=adapter.variables)
    adapted = Trainer(objective, optax.sgd(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2).build(gpus("sm90", 2, limit=ROOMY)), split=1)
    plan = planned(adapted, TEXT)
    assert read(plan) == [(True, False), (True, True)] and plan.get("loop_gathered") is True, read(plan)


def test_a_tight_looped_start_reads_its_block_gathered_at_its_jump_where_the_place_holds_it(
        tmp_path, monkeypatch):
    """A tight initial miss still fits the gathered candidate on its next compile, which a roomy start at
    'minimal' asks second (`PLACES`)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    roomy = planned(*looped_decoder(ROOMY, REMAT_POLICIES["minimal"]))
    assert read(roomy) == [(True, False), (True, True)] and roomy.get("loop_gathered") is True, roomy
    sharded, gathered = roomy["probes"]
    room = ROOMY - gathered["headroom"] + (sharded["headroom"] - gathered["headroom"]) // 2
    plan = planned(*looped_decoder(room))
    # Its start, missing at XLA's effort, jumps at that effort, an effort change only past the jump's miss
    # (row 19657: the start at XLA's default effort was its second compile).
    assert read(plan) == [(False, False), (True, True)] and plan.get("loop_gathered") is True, read(plan)
    assert all(probe.get("pipelined") for probe in plan["probes"]), plan["probes"]
    assert plan["jump"]["jumped"] and plan["jump"]["rung"].get("loop_gathered") is True, plan["jump"]


def test_a_looped_walk_stepping_down_to_room_for_its_gathered_copy_asks_it_gathered_first(tmp_path,
                                                                                            monkeypatch):
    """A looped start that misses at one microbatch, whose miss quotes room at two for its block read
    gathered, asks two gathered first (`FitSearch.fold_gathered`): two compiles where its walk fitted two
    with the block where it lies and asked it gathered after, three."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    whole = planned(*looped_decoder(ROOMY))
    halved = planned(*looped_decoder(ROOMY, split=2))
    assert read(whole) == read(halved) == [(True, False), (True, True)], (read(whole), read(halved))
    assert whole.get("loop_gathered") is True, whole
    # Between the sharded block's need at one microbatch and the gathered one's at two.
    short, held = (ROOMY - plan["probes"][at]["headroom"] for plan, at in ((whole, 0), (halved, 1)))
    assert held < short, (held, short)
    plan = planned(*looped_decoder((short + held) // 2, split="auto"))
    assert read(plan) == [(False, False), (True, True)] and plan.get("loop_gathered") is True, plan
    assert plan["probes"][-1]["split"] == 2 and not plan.get("jump", {}).get("jumped"), plan


HYBRID_TEXT = {"text": (np.arange(16 * (SEQ + 1)).reshape(16, SEQ + 1) * 7 % 1024).astype(np.int32)}
"""Sixteen rows of 512 tokens over a vocabulary of 1024."""


def hybrid(limit: int, remat: str | None = None, split: int | str = "auto", *, layers: int = 2,
           routed: tuple[int, ...] = (1,), devices: int = 1) -> Trainer:
    """A bf16 decoder of gated delta net layers, each fourth layer (the last of two) an attention layer, whose
    feed-forwards at `routed` route 32 experts, two a token, on a compile-only B300: its experts' weights,
    which each microbatch reads whole, outweigh its activations."""
    from dew.registry import models

    delta = {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_key_head_dim": 64,
        "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4}}
    period = min(layers, 4)
    types = tuple("attention" if index % period == period - 1 else "linear_attention"
                  for index in range(layers))
    model = models.build("causal_transformer", vocab_size=1024, emb_features=512, num_layers=layers,
                         num_heads=4, num_kv_heads=2, head_dim=64, mlp_features=1536, max_seq_len=SEQ,
                         dtype="bfloat16", layer_types=types,
                         kinds={"attention": {}, "linear_attention": {"mixer": delta}},
                         mixture={"experts": 32, "top_k": 2, "layers": routed},
                         **({} if remat is None else {"remat": REMAT_POLICIES[remat]}))
    return Trainer(LMObjective(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                   mesh=MeshSpec(fsdp=devices).build(gpus("sm103", devices, limit=limit)), split=split)


def test_a_hybrid_whose_experts_outweigh_its_activations_trains_recomputing_at_fewer_microbatches(
        tmp_path, monkeypatch):
    """A gated delta net and mixture-of-experts hybrid whose device holds its step whole recomputing nothing
    at four microbatches, not at two, where a remat fits at two: its plan takes the remat at two
    microbatches, whose update its compiled programs read as faster, each microbatch reading every expert's
    weights (row 16509), where the search, which reads memory alone, took four microbatches recomputing
    nothing. The remat at two compiles first (`repricing.outpaced`); on one device, no weight gathered, the
    four's floor is its model's work alone (`repricing.Floor`), which bounds them under the remat's update,
    so they compile too and are repriced to the remat (row 21183: an uncompiled roofline, no bound, priced
    them slower and left them uncompiled). Its kernels XLA's, which the pricing reads as any program, to
    compile in a group's time. While its start compiles, it lowers the step its miss asks next,
    its next split recomputing nothing (`FitSearch.beside_start`; row 20727: a two-B300 start traced and
    lowered that step for 47 s after its 80 s miss): its compile ends only once this thread traces beside it
    (`beside_compile`), however soon XLA finishes it."""
    from dew.nn.kernels.generation import chosen

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    with chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla"):
        whole4, kept2 = (need_ahead(hybrid(ROOMY, remat, split), HYBRID_TEXT)
                         for remat, split in ((None, 4), (CONTEXT, 2)))
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plans"))
        with beside_compile():
            plan = planned(hybrid(max(whole4, kept2)), HYBRID_TEXT)
    asked = [(probe["split"], probe["remat"], probe["fits"]) for probe in plan["probes"]]
    # Lowered beside its start's compile: its next split, at the start's place.
    assert plan["lowered_beside"]["split"] == 2, (plan["lowered_beside"], asked)
    # Recomputing nothing, the step misses at two microbatches.
    assert (2, None, False) in asked, (whole4, kept2, asked)
    fitted = [(split, remat is None) for split, remat, fits in asked if fits]
    assert fitted[:2] == [(2, False), (4, True)], (whole4, kept2, asked)
    # The remat its record names, by name or by its lists, recomputes something.
    remat = plan["remat"]
    lists = ({"recompute": REMAT_POLICIES[remat].recompute, "save": REMAT_POLICIES[remat].save}
             if isinstance(remat, str) else remat)
    assert plan["split"] == 2 and lists is not None, (whole4, kept2, asked)


def test_a_two_gpu_hybrids_start_compiles_its_finer_split_and_keeps_each_links_plan_under_its_figure(
        tmp_path, monkeypatch):
    """The hybrid above over two GPUs' FSDP mesh, its run stating no FSDP link, its gathers priced at the
    figure a resumed run read for the placement they span (`link_topology`), read as its mesh is placed,
    before its search compiles a step (`StepCompiler.calibrated`, row 21131). Its start, missing at two
    microbatches recomputing nothing, compiles the remat at two and prices its update at most against the
    finer split's floor (`repricing.outpaced`, `repricing.Floor`). Every collective of the remat's update
    priced (row 21332: its expert all-to-alls and its gradients' reductions over the slow link, 7.6 s at
    most), the four calls' gathers at fewest (2.4 s) bound the finer split above it over neither link: it
    compiles and fits, and over the slow link its update at fewest (6.5 s) is below the remat's at most, so
    the plan keeps it; over a fast one its gathers at four microbatches outweigh the remat's at two, and
    it is repriced to the remat (`FitSearch.repriced`; row 21135). Each plan is kept under the figure that
    priced it: the fast run searches its own, never the slow run's record, and the slow run again starts at
    its own (row 21137: records were kept under the run's stated FSDP rate alone, none here). Its devices'
    room is halfway between what its step at two microbatches holds recomputing nothing and what its remats
    there hold, each as its search compiles it under a limit (`planned`), which holds more than with room to
    spare (a routed expert's derivative at 'save_dot_except_mlpwi', 0.89 GiB of temporaries with room to
    spare, 0.93 under a limit that room fit)."""
    from dew.distributed.placement import link_topology
    from dew.mesh import FSDP_AXIS
    from dew.nn.kernels.generation import chosen

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    with chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla"):
        whole4, kept2 = (need_ahead(hybrid(ROOMY, remat, split, devices=2), HYBRID_TEXT)
                         for remat, split in ((None, 4), ("minimal_with_scan_and_conv", 2)))
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "limited"))
        limited = planned(hybrid(max(whole4, kept2), devices=2), HYBRID_TEXT)
        held = [(probe["remat"] is not None, limited["pool"]["limit"] - probe["headroom"])
                for probe in limited["probes"] if probe["split"] == 2]
        recomputing, whole2 = (max(need for remat, need in held if remat),
                               min(need for remat, need in held if not remat))
        room = (recomputing + whole2) // 2
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plans"))
        plans = []
        for figure in (1.0e7, 1.0e13, 1.0e7):
            trainer = hybrid(room, devices=2)
            trainer._compiler._resumed_links = {link_topology(trainer.device_mesh, FSDP_AXIS): figure}
            plan = planned(trainer, HYBRID_TEXT)
            plans.append((plan["split"], plan["remat"] is not None,
                          [(probe["split"], probe["fits"]) for probe in plan["probes"]]))
    (slow, recomputes, asked), (fast, fast_recomputes, fast_asked), (again, _, again_asked) = plans
    assert (slow, recomputes, fast, fast_recomputes, again) == (4, False, 2, True, 4), plans
    assert (4, True) in asked and (4, True) in fast_asked and (1, False) in fast_asked, plans
    assert again_asked == [(4, True)], plans


@contextlib.contextmanager
def beside_compile() -> Iterator[None]:
    """The first compile on the compile point's pool (`compiling.submitted`, its threads `dew-compile_<n>`,
    not one begun behind on `dew-compile-ahead`), the start's, which its search runs beside its main thread
    (`FitSearch.beside_start`), ends only once the main thread has begun a trace after it began (the step
    lowered beside it), or two minutes on: what a search lowers beside its start's compile is lowered
    whatever XLA's pace, the compile still running when the search reads whether it runs. Every later one
    ends as XLA ends it: the programs a start compiles together past its search (`ahead.started`) are waited
    on by the main thread, which traces nothing meanwhile (held as the first was, each held the two
    minutes). Heard through JAX's events of a trace and of a backend compile, each timed where it ends
    (`jax.monitoring`), the tests' persistent cache off."""
    traced: list[float] = []
    held = threading.Lock()

    def heard(event: str, duration: float, **_) -> None:
        now = time.monotonic()
        if threading.current_thread() is threading.main_thread() and EVENTS.get(event) == "traced":
            traced.append(now - duration)
        elif (threading.current_thread().name.startswith("dew-compile_") and event == BACKEND
              and held.acquire(blocking=False)):
            begun = now - duration
            while not any(start >= begun for start in traced) and time.monotonic() < now + 120:
                time.sleep(0.05)

    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        yield
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)


def test_a_step_lowered_beside_a_compile_raises_what_its_lowering_raised_only_where_it_is_asked():
    """A step lowered ahead of its ask, beside a compile (`ladder.Beside`), holds what its lowering raised (a
    finer split no kernel admits): the compile beside it never raises that, a start that fits never reads it,
    and the ask of that step raises it; a step lowered whole owes its work to its first ask alone, and its
    lowering, which asks its step itself, reads nothing held for it until it settles."""
    from dew.training.candidate import ProbeCosts
    from dew.training.ladder import Beside

    beside, work = Beside(), ProbeCosts()
    refused = ValueError("no kernel admits the split's shape")

    def refusing() -> ProbeCosts:
        raise refused

    assert (beside.hold((2, "finer"), refusing), beside.hold((4, "finest"), lambda: work)) == (False, True)
    # A lowering that asks its own step (`FitSearch.lowered_here`'s) reads none held for it yet.
    assert beside.hold((8, "asked"), lambda: beside.owed((8, "asked")) or work)
    assert beside.owed((8, "asked")) == work
    with pytest.raises(ValueError) as raised:
        beside.owed((2, "finer"))
    assert raised.value is refused
    assert (beside.owed((4, "finest")), beside.owed((4, "finest")), beside.held) == (work, None, {})


CONTEXT = "minimal_with_context_mixer_normed_delta_proj_scan_and_conv"
"""The ladder's rung keeping every product's output, the attention's context, the norms' outputs and the
delta rule's scan and conv: its backward recomputes no product."""


def test_a_hybrid_moe_start_short_of_all_but_its_elementwise_values_jumps_to_the_context_rung(
        tmp_path, monkeypatch):
    """An eight-layer hybrid MoE decoder, three gated delta net layers to an attention layer and experts
    routed in every layer (`hybrid`, one microbatch), as a 35B-A3B hybrid's first eight: its start, on a
    device holding its step at the context rung and not at the rung that recomputes its delta rule's memory
    alone, misses, and its second compile, priced off the start's whole schedule, is the context rung, its
    narrow copies, options and split as the start's, and fits; on a device short of every rung by more than
    recomputing everything frees, the search asks the place priced nearest fitting and refuses
    (`refused_at_closest`; row 19633: the 35B's start read no rung as fitting and compiled 'full' without its
    copies, recomputing every expert's products, where the context rung fit with 28 GiB to spare). Two
    devices' effort O1 is the looped decoder's witnesses' (row 19657)."""
    from dew.nn.kernels.generation import chosen

    def cut(limit: int, remat: str | None = None) -> Trainer:
        return hybrid(limit, remat, 1, layers=8, routed=tuple(range(8)))

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    with chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla"):
        recurrent, context, full = (need_ahead(cut(ROOMY, remat), HYBRID_TEXT)
                                    for remat in ("all_but_recurrence_memory", CONTEXT, "full"))
        assert full < context < recurrent, (full, context, recurrent)
        # A tight device can get a different XLA schedule from ROOMY. The refusal
        # already measures its first miss, before searching for the nearest place.
        limit = 2 * full - recurrent
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "refused"))
        with pytest.raises(PlanRefused) as refused:
            planned(cut(limit), HYBRID_TEXT)
        refused_at_closest(refused.value)
        headroom = refused.value.probes[0].headroom
        assert headroom is not None and headroom < 0, refused.value.probes
        tight_start = limit - headroom
        assert context < tight_start, (full, context, tight_start, recurrent)
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "plan"))
        plan = planned(cut((context + min(recurrent, tight_start)) // 2), HYBRID_TEXT)
    probes = plan["probes"]
    assert [probe["fits"] for probe in probes] == [False, True], (full, context, recurrent, probes,
                                                                  plan.get("jump"))
    assert probes[1]["remat"] == CONTEXT and plan["remat"] == CONTEXT, (probes, plan.get("jump"))
    kept = ("narrow", "split", "pipelined", "xla_defaults")
    assert all(probes[1].get(at) == probes[0].get(at) for at in kept), probes


@contextlib.contextmanager
def _overlap_listener(*, hold_beside: bool = False, wait_overlap: bool = False
                      ) -> Iterator[dict[str, object]]:
    """Observe XLA backend compiles through JAX monitoring without monkeypatching Dew internals."""
    lowered_at: list[float] = []
    speculate_done = threading.Event()
    first_held = threading.Event()
    state: dict[str, object] = {"threads": [], "overlapped": False}
    active_pool = [0]
    cond = threading.Condition()

    def heard(event: str, duration: float, **_) -> None:
        now = time.monotonic()
        name = threading.current_thread().name
        if threading.current_thread() is threading.main_thread() and EVENTS.get(event) == "lowered":
            lowered_at.append(now)
        elif event == BACKEND:
            with cond:
                threads = state["threads"]
                assert isinstance(threads, list)
                threads.append(name)
            if hold_beside and name.startswith("dew-speculate"):
                speculate_done.set()
            elif hold_beside and name.startswith("dew-compile_") and not first_held.is_set():
                first_held.set()
                begun = now - duration
                for _ in range(3000):
                    if speculate_done.is_set():
                        break
                    if any(t >= begun for t in lowered_at):
                        speculate_done.wait(timeout=0.5)
                        break
                    speculate_done.wait(timeout=0.02)
            elif wait_overlap and name.startswith("dew-compile_"):
                with cond:
                    active_pool[0] += 1
                    try:
                        if active_pool[0] >= 2:
                            state["overlapped"] = True
                            cond.notify_all()
                        else:
                            cond.wait(timeout=0.4)
                    finally:
                        active_pool[0] -= 1

    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        yield state
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)


def test_fit_search_beside_start_compiles_next_split_concurrently_with_serial_parity(tmp_path, monkeypatch):
    """While a cold start compiles at `split=1`, `FitSearch.beside_start` lowers and submits `split=2` on
    `dew-speculate`, consuming the prefetched executable on the next probe without recompiling and matching
    the serial search probe-for-probe; a peer rejecting `Prefetch.take` votes to recompile together."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from test_compile_ahead import BATCH, SEQ_LEN, VOCAB, fine_tune
    from token_support import token_rows

    from dew.distributed.batches import batch_shardings
    from dew.nn.kernels import admission, compiling
    from dew.nn.kernels.generation import chosen
    from dew.training._candidates import candidate_for
    from dew.training.ahead import _targeted, step_batch, stepping_whole
    from dew.training.planning import FitSearch

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "cal"))
    with chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla"):
        need1 = need_ahead(hybrid(ROOMY, None, 1), HYBRID_TEXT)
        need2 = need_ahead(hybrid(ROOMY, None, 2), HYBRID_TEXT)
    assert need2 < need1, (need1, need2)
    room = (need1 + need2) // 2

    # Run parallel arm first with 2 compile slots so 2-vCPU CI containers exercise overlap deterministically.
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "beside_parallel"))
    with (admission.using_slots(admission.CompileSlots(lambda: 2)),
          chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla"),
          _overlap_listener(hold_beside=True) as observed):
        parallel_plan = planned(hybrid(room), HYBRID_TEXT)
    compiled_beside = parallel_plan.get("compiled_beside")
    assert isinstance(compiled_beside, dict) and compiled_beside.get("split") == 2, parallel_plan
    threads = observed["threads"]
    assert isinstance(threads, list) and any(t.startswith("dew-speculate") for t in threads), threads

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "beside_serial"))
    with (admission.using_slots(admission.CompileSlots(lambda: 1)),
          chosen(attention="xla", gated_delta_rule="xla", grouped_matmul="xla")):
        serial_plan = planned(hybrid(room), HYBRID_TEXT)
    assert (parallel_plan["split"], parallel_plan["remat"]) == (serial_plan["split"], serial_plan["remat"])
    par_probes, ser_probes = parallel_plan.get("probes"), serial_plan.get("probes")
    assert isinstance(par_probes, list) and isinstance(ser_probes, list)
    assert [(p["split"], p["remat"], p["fits"]) for p in par_probes if isinstance(p, dict)] == [
        (p["split"], p["remat"], p["fits"]) for p in ser_probes if isinstance(p, dict)]

    # Verify rank-disagreed Prefetch.take votes to recompile instead of diverging.
    disagreed = [False]

    def peer_misses_prefetch(value):
        if value is True and not disagreed[0]:
            disagreed[0] = True
            return [True, False]
        return [value]

    small_batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    small_trainer = fine_tune(MeshSpec().build(gpus("sm80", limit=ROOMY)), split=1)
    with (stepping_whole(), _targeted(small_trainer, small_batch, what="step",
                                      platforms=(frozenset({"gpu"}),)) as at):
        mesh = small_trainer.device_mesh
        stepped = step_batch(small_trainer, small_batch)
        stepping = small_trainer._stepping()
        with stepping.traced_on(mesh, {}) as schedule:
            low_cand = candidate_for(stepping, at.start.abstract, stepped, schedule,
                                     batch_shardings(mesh, stepped), NamedSharding(mesh, P()), 1, narrow=True)
            search = FitSearch(
                lambda split, *_a, **_kw: low_cand, lambda _c: None, small_trainer.objective, mesh,
                xla_defaults=False, narrow=True, ns_group=None, base=None, resumed=None,
                gather=peer_misses_prefetch)
            with search.beside.compiling(2):
                key = (1, search.rung())
                opts = search.compiled_options(low_cand)
                search.beside.seed(key, low_cand.lowered, opts,
                                   compiling.Attempt(None, RuntimeError("seeded sentinel")))
                with Compiles(None) as compiles:
                    _, _, _, probe, _ = search.measured(1, low_cand)
                assert disagreed[0] and compiles.count >= 1 and probe.fits, (
                    disagreed[0], compiles.count, probe)


def test_frontier_below_and_compile_ahead_started_compile_in_parallel_with_serial_parity(
        tmp_path, monkeypatch):
    """`FitSearch.below` compiles unasked lighter frontier rungs in parallel waves and `ahead.started()`
    compiles independent companion and multi-suite validation programs concurrently with serial parity."""
    from test_compile_ahead import BATCH, PREVIEW, SEQ_LEN, VOCAB, fine_tune
    from token_support import token_rows

    from dew.checkpoints import Checkpoints, Keep
    from dew.data.sources.memory import Memory
    from dew.nn.kernels import admission
    from dew.nn.kernels.generation import chosen
    from dew.training.ahead import _targeted, compile_ahead, step_batch, stepping_whole

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "cal_below"))
    with chosen(attention="xla"):
        below_room = need_ahead(decoder(ROOMY, "minimal", tiled=True), TEXT)

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    val_a = Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=1)).batch(BATCH)
    val_b = Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=2)).batch(BATCH // 2)
    fit_args = {"steps": 4, "eval_every": 2, "preview": True, "validation": {"a": val_a, "b": val_b}}

    def run_below(subdir: str) -> dict:
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / subdir))
        trainer = decoder(below_room)
        with (chosen(attention="xla"), stepping_whole(),
              _targeted(trainer, TEXT, what="step", platforms=(frozenset({"gpu"}),)) as at):
            trainer._compiled_plan(at.start.abstract, step_batch(trainer, TEXT), None, frontier=True,
                                   placed=at.start.placed_variables)
        return record(trainer.plan, "plan")

    def run_started(subdir: str):
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / subdir))
        trainer = fine_tune(MeshSpec().build(gpus("sm80", limit=ROOMY)), split=1, samples=PREVIEW,
                            checkpoints=Checkpoints(str(tmp_path / f"ckpt_{subdir}"),
                                                    keep=Keep(ranked=False)))
        return compile_ahead(trainer, batch, fit=fit_args)

    # Run parallel arms with 2 compile slots so 2-vCPU CI containers exercise overlap deterministically.
    with admission.using_slots(admission.CompileSlots(lambda: 2)):
        with _overlap_listener(wait_overlap=True) as below_obs:
            par_plan = run_below("below_parallel")
        with _overlap_listener(wait_overlap=True) as started_obs:
            parallel_started = run_started("started_parallel")
    assert below_obs["overlapped"] and started_obs["overlapped"], (below_obs, started_obs)

    with admission.using_slots(admission.CompileSlots(lambda: 1)):
        ser_plan = run_below("below_serial")
        serial_started = run_started("started_serial")
    assert set(parallel_started.starts) == set(serial_started.starts)
    par_light, ser_light = par_plan.get("lighter"), ser_plan.get("lighter")
    assert isinstance(par_light, list) and isinstance(ser_light, list)
    assert [(p["split"], p["remat"], p["fits"]) for p in par_light if isinstance(p, dict)] == [
        (p["split"], p["remat"], p["fits"]) for p in ser_light if isinstance(p, dict)]


@pytest.mark.distributed
def test_two_processes_admit_collective_compiles_with_differing_rank_local_limits(tmp_path):
    """Two processes compiling the same collective lowerings with differing rank-local `LIMIT_EXIT` options
    rendezvous on the same production `compile-admit` stream in both `attempts` and `xla_compiled` without
    splitting across option keys."""
    from pathlib import Path

    from process_support import run_pool

    read_rounds = Path(__file__).with_name("read_rounds_worker.py")
    reports = run_pool("collective_admission", tmp_path / "admit", 2, script=read_rounds, timeout=300)
    assert reports[0]["option_key"] != reports[1]["option_key"], reports
    assert reports[0]["tag_a"] == reports[1]["tag_a"] and reports[0]["stream_a"] == reports[1]["stream_a"]
    assert reports[0]["tag_b"] == reports[1]["tag_b"] and reports[0]["stream_b"] == reports[1]["stream_b"]
    assert all(report["ok"] and report["rounds_a"] >= 1 and report["rounds_b"] >= 1 for report in reports)
    assert reports[0]["setup_fail_kind"] == "_Rank0SetupBoom", reports
    assert reports[1]["setup_fail_kind"] == "PeerFailure" and not reports[1]["setup_fail_compiled"], reports
