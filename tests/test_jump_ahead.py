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
from dew.nn.backbones.decoder_block import DECODER_REMAT, REMAT_POLICIES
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


@functools.cache
def need(remat: str | None, tiled: bool = False, looped: bool = False) -> int:
    """What the step needs at `remat`, its head tiled where `tiled`, its layers looped where `looped`: a
    room past all less the headroom its first compile left there."""
    return ROOMY - planned(decoder(ROOMY, remat, tiled, looped), TEXT)["probes"][0]["headroom"]


@pytest.mark.parametrize(("remat", "tiled"), [("minimal", True)], ids=["remat-and-tile"])
def test_a_tight_start_compiles_second_a_place_that_fits(tmp_path, monkeypatch, remat, tiled):
    """The decoder started without recomputation, its head whole, on an H100 whose allocator holds what
    its step needs at `remat` (its head tiled where `tiled`): its second compile is the place the start's
    whole schedule reads as fitting, and that place fits (the fitting place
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
    plan = planned(decoder(room), TEXT)
    probes = plan["probes"]
    assert [probe["fits"] for probe in probes] == [False, True], (probes, plan.get("jump"))
    # The jump's place is the ladder's own: a keep spent from its forecast quote can cost a place its fit
    # (row 15751), so a jump keeps nothing beside the place's saves.
    jump = plan["jump"]
    assert "kept" not in jump and jump["rung"]["remat"] in (*REMAT_POLICIES, None), jump


HEAVY_TEXT = {"text": (np.arange(4 * (SEQ + 1)).reshape(4, SEQ + 1) * 7 % 256).astype(np.int32)}
"""A batch of four rows over a vocabulary of 256: its logits and activations light beside a wide block's
weights, as a 9B's step's are beside its block (the regime where a jump's place clears little)."""


def looped_decoder(limit: int, policy=None, *, heavy: bool = False, gathered: bool = False
                   ) -> tuple[Trainer, dict]:
    """The decoder (`Sourced`) with its middle layers looped twice, the loss weighing each pass's exit alike,
    fully sharded over two compile-only H100s whose allocators hold `limit` bytes, its step whole,
    recomputing as `policy` states (a `DECODER_REMAT` place; its model's own where None), its loop reading
    its block gathered as the run states where `gathered`; and the batch it steps on. A `heavy` one's block
    weights outweigh its step's activations (`HEAVY_TEXT`)."""
    from dew.nn.backbones.decoder_stack import Loop

    shape = ({"vocab_size": 256, "emb_features": 1024, "num_heads": 8, "mlp_features": 8192} if heavy
             else {"vocab_size": VOCAB, "emb_features": 128, "num_heads": 2, "mlp_features": 512})
    model = Sourced(num_layers=4, max_seq_len=SEQ, loop=Loop(2, layers=(1, 3), gathered=gathered), **shape)
    model = model if policy is None else model.with_remat(policy)
    objective = LMObjective(model, seq_len=SEQ, pass_weights="mean")
    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2).build(gpus("sm90", 2, limit=limit)), split=1)
    return trainer, HEAVY_TEXT if heavy else TEXT


def planned(trainer: Trainer, batch: dict) -> dict:
    """The plan `trainer`'s step on `batch` compiled ahead settles (`compile_ahead`)."""
    from dew.training.ahead import compile_ahead

    return record(compile_ahead(trainer, batch).plan, "plan")


def reducing(trainer: Trainer, batch: dict) -> tuple[dict, int]:
    """The plan `trainer`'s step on `batch` compiled ahead settles, and how many reductions (all-reduces and
    reduce-scatters, fused or not) the executable it admits holds: a looped block read gathered reduces its
    gradient once a layer, not once a pass."""
    from dew.telemetry.instrumentation import hlo_instructions

    plan = planned(trainer, batch)
    assert trainer.executable is not None
    return plan, sum(1 for instruction in hlo_instructions(trainer.executable).values()
                     if {"all-reduce", "reduce-scatter"} & {instruction.op, *instruction.fused})


def read(plan: dict) -> list[tuple[bool, bool]]:
    """Each compile of `plan`'s search: whether it fit, and whether it read the looped block gathered."""
    return [(probe["fits"], probe.get("loop_gathered", False)) for probe in plan["probes"]]


@pytest.mark.parametrize("policy", DECODER_REMAT, ids=[str(index) for index in range(len(DECODER_REMAT))])
def test_a_roomy_looped_start_reads_its_block_gathered_within_two_compiles(tmp_path, monkeypatch, policy):
    """A looped decoder fully sharded over two H100s with room to spare, recomputing as each place of a
    decoder's ladder states: its start fits at its one compile, and its block read gathered once (one
    reduce-scatter of its gradient a layer where each pass reduced its own) is its second, taken as it
    fits, its headroom holding the copy and the gradient's partial sum the planner reads off the placed
    state; the plan admitted reads it gathered (row 15418)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    plan = planned(*looped_decoder(ROOMY, policy))
    assert read(plan) == [(True, False), (True, True)] and plan.get("loop_gathered") is True, plan


def test_a_plan_reading_its_block_gathered_runs_the_program_a_run_stating_it_runs(tmp_path, monkeypatch):
    """The program a roomy looped start's plan admits, its block read gathered by its search, reduces as a
    run that states its loop gathered reduces, fewer times than the snug start's sharded one, which reduces
    each pass's gradient (row 15418: the plan's gathering is the program it runs, not its label). The snug
    start, on H100s whose allocators hold its sharded step and an eighth of its block's weights, less than
    the gathered copy and partial gradient the search prices for reading the block gathered (half the
    block's weights apart over FSDP 2, each in the read dtype and its gradient's), fits at its one compile
    and its headroom holds no gathered copy, so it asks no second, its plan sharded (row 15418). The margin
    is the search's own quote's, never the two programs' temporaries, which an arithmetic rewrite may order
    either way."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    trainer, batch = looped_decoder(ROOMY)
    roomy, chosen = reducing(trainer, batch)
    sharded, _ = roomy["probes"]
    shapes = jax.eval_shape(trainer.objective.model.init, jax.random.key(0), np.ones((1, SEQ), np.int32))
    block = sum(leaf.size * leaf.dtype.itemsize for name in ("layers_1", "layers_2")
                for leaf in jax.tree.leaves(shapes["params"][name]))
    room = ROOMY - sharded["headroom"] + block // 8
    snug, kept = reducing(*looped_decoder(room))
    _, stated = reducing(*looped_decoder(ROOMY, gathered=True))
    assert read(roomy)[-1] == (True, True) and read(snug) == [(True, False)], (roomy, snug)
    assert "loop_gathered" not in snug, snug
    assert chosen == stated < kept, (chosen, stated, kept)


def test_a_tight_looped_start_compiles_its_jump_gathered_only_where_the_place_holds_the_copy(
        tmp_path, monkeypatch):
    """A looped decoder whose block's weights outweigh its step's activations, on H100s holding what its
    step needs recomputing as `minimal` states: its start misses, and its second compile is the place its
    schedule reads as fitting, which fits, the jump its plan. The place reads its block gathered exactly where
    what it clears the start's shortfall by holds the copy its quote prices (`gathered_copy`), sharded where
    it does not, as before row 15418: which side this room falls on is XLA's schedule's (a JAX upgrade moved
    it from sharded to gathered), that the jump follows its quote and fits is the plan's. 180 MiB less, the
    climb's rung asks its block gathered, the copy and partial sum priced where they live in its schedule
    (`memory.gathered_rise`), not whole on its peak (row 16021: a 9B run never gathered), and takes it where
    its compile fits, the judge of a price that bounds the rise below."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    minimal = planned(*looped_decoder(ROOMY, REMAT_POLICIES["minimal"], heavy=True))
    room = ROOMY - minimal["probes"][0]["headroom"]
    plan = planned(*looped_decoder(room, heavy=True))
    jump, (start, placed) = plan["jump"], read(plan)[:2]
    # What the place frees, read before the copy's room was taken from it.
    frees = jump["freed"] + (jump["copy"] if placed[1] else 0)
    assert start == (False, False) and placed[0] and jump["jumped"], plan
    assert jump["copy"] is not None and placed[1] == (frees - jump["short"] >= jump["copy"]), jump
    climbed = planned(*looped_decoder(room - 180 * 2 ** 20, heavy=True))
    asked = read(climbed)[-1]
    assert asked[1] and climbed.get("loop_gathered", False) is asked[0], read(climbed)
    # A head's 1000 peak, a loop of 300 a phase: 500 + 200 fit under it, 900 moves it in by 400; none: whole.
    from dew.training.memory import Held, LiveProfile, gathered_rise
    phases = ((1000, "jvp(f)/head", 0), (300, "jvp(f)/layers_1", 3), (300, "transpose(jvp(f))/layers_1", 6))
    profile = LiveProfile(tuple(Held(size, f"jit(f)/{scope}", (), scaled=False, residual=False, trace=0,
                                     start=start, end=start + 2, buffer=index, storage=index)
                                for index, (size, scope, start) in enumerate(phases)))
    assert [gathered_rise(profile, span, copied, 200) for span, copied in (((1, 2), 500), ((1, 2), 900),
                                                                           ((5, 6), 900))] == [0, 400, 1100]


def test_a_looped_adapters_gathered_copy_prices_the_frozen_base_its_passes_gather(tmp_path, monkeypatch):
    """A low-rank adapter over the looped decoder, its base frozen, fully sharded over two H100s with room to
    spare: the step's view thaws the frozen base into the parameters its passes read, so reading its block
    gathered gathers the base's matrices, and the planner prices them, its adapter's factors too small to
    shard pricing nothing (row 15766: the quote read the trained factors alone, so it asked no gathered
    compile). Its start fits at its one compile, and its block read gathered is its second."""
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
    """The looped decoder on H100s holding what its step needs recomputing as `minimal` states and half its
    block's gathered copy beside it: its start misses, and its second compile is the place its schedule
    reads as fitting, read gathered, as what that place clears the start's shortfall by holds the copy on
    every process; it fits, the gathered jump its plan (row 15418: within the search's two compiles)."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    sharded, gathered = planned(*looped_decoder(ROOMY, REMAT_POLICIES["minimal"]))["probes"]
    room = ROOMY - gathered["headroom"] + (sharded["headroom"] - gathered["headroom"]) // 2
    plan = planned(*looped_decoder(room))
    assert read(plan) == [(False, False), (True, True)] and plan.get("loop_gathered") is True, plan
    assert plan["jump"]["jumped"] and plan["jump"]["rung"].get("loop_gathered") is True, plan["jump"]
