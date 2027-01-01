"""A tight start's second compile at the place its whole schedule reads as fitting (`FitSearch.jumped`), on a
compile-only H100, whose compile states the live intervals of its buffers
(`dew.training.live_buffers.Assignment.intervals`; a CPU's states none)."""

import contextlib
import dataclasses
import threading
import time
from collections.abc import Iterator

import jax
import numpy as np
import optax
import pytest
from test_compile_ahead import gpus, need_ahead

from dew._records import record
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.telemetry.compiles import BACKEND, EVENTS, Compiles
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


def read(plan: dict) -> list[tuple[bool, bool]]:
    """Each compile of `plan`'s search: whether it fit, and whether it read the looped block gathered."""
    return [(probe["fits"], probe.get("loop_gathered", False)) for probe in plan["probes"]]


PLACES = ("minimal", "all_but_recurrence_memory",
          "minimal_with_context_mixer_normed_delta_proj_scan_and_conv",
          "minimal_with_context_delta_proj_scan_and_conv", "save_dot_except_mlpwi", "full")
"""The places of the decoder ladder (`dew.nn.backbones.decoder_block.DECODER_REMAT`) whose steps this
attention decoder tells apart: the ladder's other places differ from these only in a scan, a conv or a delta
rule's projections, none of which this decoder runs, so each compiles one of these steps."""


@pytest.mark.parametrize("policy", PLACES)
def test_a_roomy_looped_start_reads_its_block_gathered_within_two_compiles(tmp_path, monkeypatch, policy):
    """Each layer reduces its gradient once when the gathered block fits beside the initial plan."""
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    plan = planned(*looped_decoder(ROOMY, REMAT_POLICIES[policy]))
    assert read(plan) == [(True, False), (True, True)] and plan.get("loop_gathered") is True, plan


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


CONTEXT = "minimal_with_context_mixer_normed_delta_proj_scan_and_conv"
"""The ladder's rung keeping every product's output, the attention's context, the norms' outputs and the
delta rule's scan and conv: its backward recomputes no product."""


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
