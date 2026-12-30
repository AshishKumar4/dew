"""A plan search's walk past a fit and its refusals (`dew.training.planning.FitSearch`,
`dew.training.refused`): the coarsest split asked first past a fit, the closest place asked without its copies
where they hold what it missed by, and a search that found no plan kept, judged by the next start, which
compiles none of it where its devices have no more room (row 20727)."""

import dataclasses

import numpy as np
import pytest
from test_plan import BATCH, LIMIT, ROWS, free, lm

from dew.distributed.placement import MeshSpec
from dew.telemetry.compiles import Compiles
from dew.training.memory import local_devices
from dew.training.planning import PlanRefused


def test_a_walk_past_a_fit_asks_the_coarsest_split_first():
    """A step that fits at the finest split is asked next at the coarsest, whose fit ends the walk: a 4B step
    that fit at 4 compiled at 2 before the 1 it ran at. Past the coarsest's miss it descends from the fit, so
    it settles at the coarsest split that fits, each asked once."""
    from dew.training.ladder import walked

    def asked(coarsest_fit: int) -> tuple[int | None, list[int]]:
        seen: list[int] = []

        def fits(split: int) -> bool:
            seen.append(split)
            return split >= coarsest_fit

        return walked((1, 2, 4, 8), 3, fits, lambda index: None, coarsest=0), seen

    assert asked(1) == (1, [8, 1])
    assert asked(2) == (2, [8, 1, 4, 2])
    assert asked(4) == (4, [8, 1, 4, 2])
    assert asked(8) == (8, [8, 1, 4])


@pytest.mark.parametrize("held", [7, 1], ids=["covering", "too-few"])
def test_the_closest_place_is_asked_without_its_copies_where_they_hold_what_it_missed_by(held):
    """A start short of far more than its narrow copies hold, whose closest place misses by a little: that
    place is asked without its copies where a release could free the miss, and its start never is, no release
    clearing it. A 4B step 389 GiB short at no recomputation missed by 4.1 GiB at full, its copies holding
    7.0: only the start was asked without them, twice, and the run moved its optimizer state to the host."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.ladder import Jump
    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch, Probe

    class Stated(FitSearch):
        """A search whose compiles' verdicts are stated: the start short by 389, full recomputation by 4 with
        its copies and fitting without them, each rung's copies freeing at most `held`."""

        compiled: list[tuple[int, bool, bool]]

        def fits_here(self, split: int) -> bool:
            rung = self.rung_now()
            full, narrow = rung.modules != start.modules, rung.narrow
            self.compiled.append((split, full, narrow))
            headroom = 1 if full and not narrow else -4 if full else -389
            self.probes.append(Probe(split, 4 // split, self.current(), headroom > 0, headroom, 0, 0,
                                     copies=held if narrow else 0))
            if headroom < 0:
                self.misses[(self.rung(), split)] = MemoryMiss(1, 1, -headroom)
                return False
            self.fits_at[self.rung()] = (split, (self.rung(), None, None), None, None, None)
            return True

        def kept(self, place, candidate, room, ratio):
            return []

        def gathered_beside(self, place, split: int) -> int:
            return split

        def jumped(self, *_):
            full = dataclasses.replace(start, modules=(model.clone(remat=REMAT_POLICIES["full"]),))
            self.unproven, self.jump = [dataclasses.replace(start, narrow=False)], {"jumped": True}
            return Jump(full, 2, 385, 389, 0, closest=True, defaults=())

    trainer = lm(policy="auto")
    search = Stated(lambda *args, **kwargs: pytest.fail("a stated search lowers nothing"), lambda _: None,
                    trainer.objective, trainer.device_mesh, xla_defaults=False, narrow=True, ns_group=None,
                    base=None, resumed=None)
    search.compiled, start = [], search.rung_now()
    (model,) = start.modules
    if held > 4:
        planned, _ = search.admitted([1, 2, 4], 0)
        assert planned.split == 1 and not planned.at.narrow and planned.at.modules != start.modules
        assert search.compiled == [(1, False, True), (4, True, True), (4, True, False), (1, True, False)]
    else:
        with pytest.raises(PlanRefused) as refused:
            search.admitted([1, 2, 4], 0)
        assert search.compiled == [(1, False, True), (4, True, True)]
        assert [refused.value.releasable(probe) for probe in refused.value.probes] == [held, held]


def test_a_search_that_found_no_plan_is_judged_by_the_next_start_which_compiles_none_of_it(monkeypatch,
                                                                                              tmp_path):
    """A fit whose devices hold no plan of its step keeps what each compile its search made asked of them. The
    next start of that step reads those on its own devices: as tight, it is refused by the same candidates and
    compiles none; with room, it searches and trains (row 20727: a 4B run compiled the same five refused steps
    at every start, 210 s, before the plan it had recorded)."""
    from affine_run import Replaying

    from dew.data.dataset import Loader
    from dew.nn.kernels import options

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})

    def started(room: int) -> tuple[int, PlanRefused | None]:
        options.release()  # As another process, holding no program of the start before.
        free(monkeypatch, room)
        with Compiles("step") as compiles:
            try:
                lm(split=1).fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
            except PlanRefused as refused:
                return compiles.count, refused
        return compiles.count, None

    searched, found = started(1 << 10)
    read, again = started(1 << 10)
    assert searched and found is not None and again is not None and read == 0, (searched, read)
    assert [(probe.split, probe.rung, probe.headroom) for probe in again.probes] == [
        (probe.split, probe.rung, probe.headroom) for probe in found.probes]
    trained, refused = started(LIMIT)
    assert trained and refused is None


def test_a_kept_refusal_is_raised_again_only_where_no_room_since_could_reach_what_its_search_skipped(
        monkeypatch):
    """A kept refusal stands for the next start only as a placed search's would (`refused.measured_whole`,
    `refused.beyond`): its search asked every rung at every split, and each candidate still misses the
    devices, at their ceilings now, by more than its rung frees without the narrow copies no compile of it
    released. Devices of the same limit with more free bytes, where a candidate misses by less than its
    copies, search afresh, as does a record whose search left a split unasked."""
    from dew.training.memory import ceiling_headroom
    from dew.training.refused import past_refusal

    mesh = MeshSpec().build()
    devices, copies, temporaries, room = local_devices(mesh), 1 << 20, 1 << 30, 1 << 29
    probe = {"split": 1, "rows": ROWS, "copies": copies, "temp": temporaries, "argument": 0, "beside": 0,
             "stopped": True, "admitted": [0, 0, temporaries],
             "rung": {"head_fused": False, "head_tile": None, "narrow": True, "ns_group": None,
                      "pipelined": True, "remat": None, "xla_defaults": False}}

    def kept(*candidates: int) -> dict:
        held = {"probes": [probe], "candidates": list(candidates), "variants": False, "alone": {}}
        return {"refused": held}

    def short(by: int) -> None:
        # The devices' free bytes at which the candidate misses by `by`, the limit as it was.
        free(monkeypatch, room)
        headroom = ceiling_headroom(devices, 0, 0, temporaries)
        assert headroom is not None
        free(monkeypatch, room - headroom - by)
        assert ceiling_headroom(devices, 0, 0, temporaries) == -by

    short(2 * copies)
    with pytest.raises(PlanRefused):
        past_refusal(kept(1), mesh, None, unplaced=True)
    assert past_refusal(kept(1, 2), mesh, None, unplaced=True) is None
    short(copies // 2)
    assert past_refusal(kept(1), mesh, None, unplaced=True) is None


def test_a_split_lowered_beside_a_compile_is_untried_and_a_place_is_screened_by_the_steps_floor():
    """A split lowered beside a compile (`FitSearch.beside_start`) and never compiled is no split measured: a
    jump's walk of the splits it left (`FitSearch.untried`) asks it, here the only one that fits, where a
    forecast passed over it. And a place is screened by the step's floor alone (`FitSearch.cheaper`,
    `repricing.Floor`), lowering nothing: asked where its floor at its split, a call's gathers once at a
    split that folds them, is below the fit's update, or where no floor is read; not where it is not (row
    21183: screened by its uncompiled roofline, an estimate, a faster place was never compiled)."""
    from types import SimpleNamespace

    from dew.nn.kernels import generation
    from dew.training.planning import FitSearch
    from dew.training.repricing import Floor, Priced

    trainer = lm(policy="auto")
    search = FitSearch(lambda *args, **kwargs: pytest.fail("the search lowers nothing here"),
                       lambda _: None, trainer.objective, trainer.device_mesh, xla_defaults=False,
                       narrow=True, ns_group=None, base=None, resumed=None)
    start, tried = search.rung_now(), []
    search.lowered[2, search.rung()] = SimpleNamespace(program=object())
    search.lowered[4, search.rung()] = SimpleNamespace(program=None)

    def fits(split: int) -> bool:
        tried.append(split)
        return split == 2

    assert search.untried([1, 2, 4], [start], fits) == 2 and tried == [1, 2], tried
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    # An update no faster than 1 s of FLOPs, nor than 0.3 s of a call's gathers a call.
    floor = Floor(1.0, 0.3, 0.1)
    priced, tighter = Priced(target, 1, 1.5, floor), Priced(target, 1, 1.0, floor)
    assert [search.cheaper(split, priced) for split in (2, 4, 8)] == [True, True, False]
    search.folded[8] = None  # Its gathers folded: once an update.
    assert search.cheaper(8, priced) and not search.cheaper(8, tighter)
    assert search.cheaper(4, Priced(target, 1, 0.0, None))


_TWO_RANK_BELOW_WORKER = """
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from jax.sharding import Mesh

from dew import _coordination
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.nn.kernels import admission
from dew.objectives.lm.objective import LMObjective
from dew.training.planning import FitSearch

rank, coordinator, out_path = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
jax.distributed.initialize(coordinator, num_processes=2, process_id=rank)
mesh = Mesh(np.array(jax.devices()), ("data",))


def run_case(kind: str) -> dict:
    lowers, taken = [0], [0]

    def lower(*_args):
        lowers[0] += 1
        if rank == 0:
            raise (ValueError("lowering boom") if kind == "ordinary" else KeyboardInterrupt("stop"))
        return SimpleNamespace(program=None, commit=None, prepare=None)

    class _RankSearch(FitSearch):
        def _taken(self, key):
            taken[0] += 1
            return super()._taken(key)

    model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2,
                              mlp_features=32, max_seq_len=16)
    obj = LMObjective(model, seq_len=16)
    search = _RankSearch(lower, lambda _: None, obj, mesh,
                         xla_defaults=False, narrow=True, ns_group=None, base=None, resumed=None)
    origin = search.rung_now()
    plan = dataclasses.replace(origin, modules=(obj.model.clone(remat=REMAT_POLICIES["full"]),))
    try:
        with admission.using_slots(admission.CompileSlots(lambda: 2)):
            search.below([2], origin, plan)
    except BaseException as failure:
        heard = vars(failure).get(_coordination.HEARD)
        return {
            "kind": type(failure).__name__,
            "message": str(failure),
            "peer_rank": getattr(failure, "rank", None),
            "heard": list(heard) if heard is not None else None,
            "lowers": lowers[0],
            "taken": taken[0],
        }
    return {"kind": None, "lowers": lowers[0], "taken": taken[0]}


report = {"rank": rank, "ordinary": run_case("ordinary"), "cancel": run_case("cancel")}
out_path.write_text(json.dumps(report))
jax.distributed.shutdown()
"""


def test_repricing_screens_each_dearer_split_once(tmp_path):
    """`repricing.lightened` remembers any split screened `DEARER` by the shared `Floor` via `attempted` and
    skips re-asking that split across non-monotone/offload rungs (`None`, `minimal`, `minimal_offloaded`,
    `full`); and `_hold_lowered` agrees via real two-process `_coordination.agreed_outcome` so ordinary
    asymmetric lowering failures defer typed `PeerFailure` with `HEARD` semantics to `fits_here` while
    one-rank cancellation aborts immediately with `PeerCancelled`."""
    import sys

    from process_support import run_pool, start_process

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels import generation
    from dew.training.planning import FitSearch
    from dew.training.repricing import Floor, Priced, attempted, lightened

    screened: list[int] = []

    class _CountedSearch(FitSearch):
        @property
        def timed(self) -> bool:
            return False

        def cheaper(self, split: int, incumbent: Priced) -> bool:
            screened.append(split)
            return super().cheaper(split, incumbent)

    trainer = lm(policy="auto")
    search = _CountedSearch(lambda *args, **kwargs: pytest.fail("the search lowers nothing here"),
                            lambda _: None, trainer.objective, trainer.device_mesh,
                            xla_defaults=False, narrow=True, ns_group=None, base=None, resumed=None)
    start = search.rung_now()
    base_model = trainer.objective.model
    r_none = dataclasses.replace(start, modules=(base_model.clone(remat=None),))
    r_min = dataclasses.replace(start, modules=(base_model.clone(remat=REMAT_POLICIES["minimal"]),))
    r_off = dataclasses.replace(start, modules=(base_model.clone(
        remat=REMAT_POLICIES["minimal_offloaded"]),))
    r_full = dataclasses.replace(start, modules=(base_model.clone(remat=REMAT_POLICIES["full"]),))

    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    priced = Priced(target, 1, 0.5, Floor(1.0, 0.3, 0.1))
    assert attempted(search, lightened(search, [2, 4], [r_none, r_min, r_off, r_full]), [], priced) is None
    assert screened == [2], screened

    script = tmp_path / "two_rank_below.py"
    script.write_text(_TWO_RANK_BELOW_WORKER)

    def launch(mode, out, processes, process_id, coordinator):
        del processes
        return start_process([sys.executable, str(mode), str(process_id), coordinator, str(out)], devices=1)

    r0, r1 = run_pool(script, tmp_path / "pool", 2, timeout=120, start=launch)
    # 1. Ordinary asymmetric exception: deferred with `HEARD` on both ranks and raised cleanly at `fits_here`.
    assert r0["ordinary"]["kind"] == "ValueError" and r0["ordinary"]["message"] == "lowering boom", r0
    assert r1["ordinary"]["kind"] == "PeerFailure" and r1["ordinary"]["peer_rank"] == 0, r1
    assert r0["ordinary"]["heard"] == [0, 1] and r1["ordinary"]["heard"] == [0, 1], (r0, r1)
    assert r1["ordinary"]["lowers"] == 2 and r1["ordinary"]["taken"] == 0, r1

    # 2. One-rank cancellation (`KeyboardInterrupt`): aborts immediately on rung 0 with `PeerCancelled` on
    # rank 1 (never delayed past the wave, so rank 1 lowers only 1 rung instead of 2).
    assert r0["cancel"]["kind"] == "KeyboardInterrupt", r0
    assert r1["cancel"]["kind"] == "PeerCancelled" and r1["cancel"]["peer_rank"] == 0, r1
    assert r1["cancel"]["lowers"] == 1 and r1["cancel"]["taken"] == 0, r1


def test_loss_shape_reuses_across_remat_and_replays_trunk_across_head_tile():
    """`StepCompiler.loss_shaped` reuses forward traces across backward-only remat climbs and replays
    `LMObjective._trunk` via `eval_jaxpr` across `head_tile` changes, while refusing to alias forward-
    affecting remat transitions (`minimal` -> `None`/`full`) or `repr=False` (`Loop.share_selection`)."""
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import Mesh

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.looping import Loop
    from dew.nn.sharding import Schedule
    from dew.objectives.lm.objective import LMObjective
    from dew.registry import mixers
    from dew.training import Trainer

    class _CountingLM(LMObjective):
        def __init__(self, model, seq_len: int):
            super().__init__(model, seq_len=seq_len)
            self.hidden_traces = 0

        def _hidden_states(self, *args, **kwargs):
            self.hidden_traces += 1
            return super()._hidden_states(*args, **kwargs)

    small = CausalTransformer(
        vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32, max_seq_len=16,
        remat=REMAT_POLICIES["minimal_with_scan_and_conv"], dtype=jnp.bfloat16)
    obj = _CountingLM(small, seq_len=16)
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    tr = Trainer(obj, optax.sgd(1e-2), key=jax.random.key(0), mesh=mesh, split=1)
    state = tr.initial_state()
    batch = {"text": np.zeros((2, 17), np.int32)}
    jax.clear_caches()
    stepping = tr._compiler.loss_shaped(tr._stepping(), Schedule(1))

    # 1. Backward-only remat change (`minimal_with_scan_and_conv` -> `minimal`) reuses cached loss trace.
    _, shapes_a, recs_a, temp_a = stepping.loss_shape(state, batch, 16, 1)
    assert obj.hidden_traces == 1
    obj.model = small.clone(remat=REMAT_POLICIES["minimal"])
    _, shapes_b, recs_b, temp_b = stepping.loss_shape(state, batch, 16, 1)
    assert obj.hidden_traces == 1
    assert (shapes_b, recs_b, temp_b) == (shapes_a, recs_a, temp_a)

    # 2. Head-tile change replays `_trunk` via `eval_jaxpr` without retracing `_hidden_states`.
    obj.head_tile = (8, 32)
    _, shapes_tiled, recs_tiled, temp_tiled = stepping.loss_shape(state, batch, 16, 1)
    assert obj.hidden_traces == 1
    tr._compiler._loss_shapes.clear()
    tr._compiler._loss_trunks.clear()
    _, shapes_fresh, recs_fresh, temp_fresh = stepping.loss_shape(state, batch, 16, 1)
    assert obj.hidden_traces == 2
    assert (shapes_tiled, recs_tiled, temp_tiled) == (shapes_fresh, recs_fresh, temp_fresh)

    # 3. Forward-affecting remat transition (`minimal` -> `None`) must NOT alias.
    obj.head_tile = None
    obj.model = small.clone(remat=REMAT_POLICIES["minimal"])
    stepping.loss_shape(state, batch, 16, 1)
    after_minimal = obj.hidden_traces
    obj.model = small.clone(remat=None)
    stepping.loss_shape(state, batch, 16, 1)
    assert obj.hidden_traces == after_minimal + 1

    # 4. `repr=False` field (`Loop.share_selection`) must NOT alias in forward loss or trunk keys.
    qsa = mixers.build("qsa_attention", indexer_n_heads=2, indexer_head_dim=8, indexer_budget=4,
                       indexer_compress_ratio=1)
    looped = CausalTransformer(
        vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32, max_seq_len=16,
        mixer=qsa, loop=Loop(steps=2, layers=(0, 1), share_selection=False), dtype=jnp.bfloat16)
    loop_obj = _CountingLM(looped, seq_len=16)
    loop_tr = Trainer(loop_obj, optax.sgd(1e-2), key=jax.random.key(0), mesh=mesh, split=1)
    loop_state = loop_tr.initial_state()
    loop_step = loop_tr._compiler.loss_shaped(loop_tr._stepping(), Schedule(1))
    loop_step.loss_shape(loop_state, batch, 16, 1)
    assert loop_obj.hidden_traces == 1
    loop_obj.model = looped.clone(loop=Loop(steps=2, layers=(0, 1), share_selection=True))
    assert repr(loop_obj.model) == repr(looped)
    loop_step.loss_shape(loop_state, batch, 16, 1)
    assert loop_obj.hidden_traces == 2

    # 5. Multi-process collective `asked_closest` keeps ordered first-fit without waving fallback defaults.
    from types import SimpleNamespace

    from dew.training.ladder import Jump
    from dew.training.planning import FitSearch, Rung

    r_base = Rung((), None, fused=False, xla_defaults=False, narrow=True)
    d0 = dataclasses.replace(r_base, xla_defaults=True)
    d1 = dataclasses.replace(r_base, xla_defaults=True, narrow=False)
    for procs, want_waves in ((2, 0), (1, 1)):
        waves: list = []
        asked_places: list = []
        dev_mesh = SimpleNamespace(devices=SimpleNamespace(
            flat=[SimpleNamespace(process_index=idx) for idx in range(procs)]))
        closest_fake = SimpleNamespace(
            asked=[r_base], mesh=dev_mesh, jump={},
            at=lambda _r: None, current=dict,
            release_covers=lambda _n: False, unproven_asked=lambda *_a: None,
            _precompile_wave=waves.append,
            asked_jump=lambda j, *_a, seen=asked_places, first=d0: (
                seen.append(j.rung), 1 if j.rung == first else None)[1],
        )
        got = FitSearch.asked_closest(
            closest_fake,
            Jump(r_base, 0, 0, 0, closest=True, defaults=(d0, d1)),
            r_base, (1,), ["start"], lambda *_a: None, lambda *_a, **_kw: None)
        assert got == 1 and len(waves) == want_waves and d1 not in asked_places, (procs, waves, asked_places)
    _check_rime_cuda_quiesces_beside_before_fitting(batch)


def _check_rime_cuda_quiesces_beside_before_fitting(batch) -> None:
    """Live Stage 6 (`rime_cuda`) GPUs quiesce speculative `beside` compiles strictly before `fitting`."""
    from types import SimpleNamespace

    from dew.training.planning import FitSearch

    class _FakeExe:
        @staticmethod
        def memory_analysis():
            return None

    events: list[str] = []
    rime_dev = SimpleNamespace(platform="rime_cuda", process_index=0,
                               client=SimpleNamespace(runtime_type="pjrt_c_api"))
    rime_mesh = SimpleNamespace(devices=SimpleNamespace(flat=[rime_dev]))
    cand = SimpleNamespace(lowered=object(), sampled=None, prepare=None, commit=None, held=0, built=0,
                           resident={}, micro=batch, most_freed=0)
    fake_search = SimpleNamespace(
        mesh=rime_mesh, ahead=None, refusals=[], probes=[],
        beside=SimpleNamespace(workers=1, quiesce=lambda: events.append("quiesce")),
        compiled_options=lambda _c: None, compiled_key=lambda *_a: "k",
        _taken=lambda _k: _FakeExe(), _retain=lambda *_a, **_kw: None,
        fitting=lambda *_a, **_kw: (events.append("fitting") is None, 1, None), current=dict,
        held=lambda _c: 0, gathers=lambda _e: None,
    )
    FitSearch.measured(fake_search, 1, cand)
    assert events == ["quiesce", "fitting"], events
