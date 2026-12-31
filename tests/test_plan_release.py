"""A plan's release of a Muon step's joined Newton-Schulz stacks (`ns_group` 1) as its search orders it
against each rung's miss (`dew.training.planning.FitSearch.searched`, `Parting`, row 12463)."""

import dataclasses
import threading

import jax
import jax.numpy as jnp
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

STATED_SEQ = 48
"""At 48 tokens a group of four peaks in activations instead, so remat frees space."""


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


def test_a_muon_step_whose_miss_a_join_of_four_covers_joins_more_than_one_stack_at_a_time(monkeypatch):
    """A Muon step that fits with its stacks joined four at a time, not all at once, parts them only as far as
    its miss asks (`Parting.group`): more than one at a time, the fewer, longer batched products (row 19914: a
    parted step iterated every stack apart, thousands of small products a step)."""
    plan = tight_plan(monkeypatch, muon_lm, muon_lm(ns_group=4))
    assert plan["ns_group"] is not None and plan["ns_group"] > 1, plan


def test_a_release_joins_as_many_stacks_at_a_time_as_cover_its_miss():
    """A release of eight stacks of one matrix each, 800 bytes joined, joins the most at a time whose copies'
    release covers the miss (`Parting.group`, `JoinedSet.held`): seven for 100 bytes, four for 400, two for
    600, each alone for all 800 or a miss no process measured; and a rung asked parted joins that many."""
    from dew.newton_schulz import JoinedSet
    from dew.training.ladder import Rung
    from dew.training.planning import Parting

    # Each group's largest join of eight one-matrix stacks of 100 bytes on one device: none alone.
    parting = Parting(800, lambda value: [value], sets=(JoinedSet((0, 200, 300, 400, 500, 600, 700, 800)),))
    assert [parting.group(short) for short in (100, 400, 600, 800, None)] == [7, 4, 2, 1, 1]
    rung = Rung.of(muon_lm().objective, xla_defaults=False, narrow=False)
    assert parting.after(rung, 400) == dataclasses.replace(rung, ns_group=4)
    # A rung a plan left joining seven at a time parts on to fewer; one at a time parts no further. What a
    # fewer frees is what it holds less than the rung's own group: from four, two free 200 and three 100.
    assert parting.after(dataclasses.replace(rung, ns_group=7), 100) == dataclasses.replace(rung, ns_group=6)
    assert parting.after(dataclasses.replace(rung, ns_group=4), 150) == dataclasses.replace(rung, ns_group=2)
    # A release measured from four at a time to one, 200 freed where four hold 400 of the joins' 800, stands
    # for all joined freeing 400: from four, two then free 100.
    parting.measured(500, 300, 4)
    assert (parting.estimate, parting.frees(2, 4)) == (400, 100)
    assert parting.after(dataclasses.replace(rung, ns_group=1), 100) is None


def test_a_muon_run_that_states_its_stacks_group_keeps_it(monkeypatch):
    def grouped(remat=None):
        return muon_lm(remat, seq=STATED_SEQ, ns_group=4)

    plan = tight_plan(monkeypatch, grouped, grouped("minimal"))
    groups = [probe["ns_group"] for probe in plan["probes"]]
    assert plan["ns_group"] is None and plan["remat"] is not None, plan
    assert groups and 1 not in groups, groups


def test_a_copy_release_is_asked_where_every_process_assents_to_one_split():
    """A release of a rung's narrow copies is asked where, at one split the pool missed, every process
    either fits already, which the release leaves fitting, or missed by no more than its copies free
    (`FitSearch.release_covers`; row 21196: a process that fit vetoed it, though the release covers every
    short one); not where each process's coverable miss is at another split, nor where one's room there is
    unread."""
    from types import SimpleNamespace

    from dew.training.planning import FitSearch

    def covers(mine: list[tuple[int, int | None]], theirs: list[int]) -> bool:
        """This process's probes of the rung, each its split and room, beside the splits the other assents
        to; every probe a miss of the pool's, its copies freeing 8 bytes."""
        probes = [SimpleNamespace(rung_key="r", fits=False, split=split, headroom=room, copies=8)
                  for split, room in mine]
        return FitSearch.release_covers(SimpleNamespace(probes=probes, gather=lambda value: [value, theirs]),
                                        "r")

    assert covers([(2, 10)], [2]) and covers([(2, -5)], [2])
    assert not covers([(2, -5), (4, -20)], [4])
    assert not covers([(2, None)], [2]) and not covers([(2, -9)], [2])


def _beside_start_case(compiling_after: tuple[bool, bool], cached: tuple[bool, bool], *,
                       deferred: bool = False, deviceless: bool = False,
                       has_remat: bool = True, deferrable: bool = True) -> tuple[list[int], int, bool]:
    """Run two-rank `FitSearch.beside_start` under controlled completion, cache, deferral, and remat."""
    from dew.nn.kernels import compiling, generation
    from dew.training.candidate import ExecutableKey
    from dew.training.contest import Contests
    from dew.training.ladder import Beside, Rung
    from dew.training.memory import CodeBounded
    from dew.training.planning import FitSearch

    @dataclasses.dataclass
    class _StubCandidate:
        program: object
        lowered: object

    low_cpu = jax.jit(lambda a: a + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    compiled_cpu = low_cpu.compile()
    exec_key = ExecutableKey("exec-key", "", ())
    lock, round_values, round_count = threading.Lock(), [], [0]
    submitted: list[int] = []
    kept_lowering: list[bool] = []
    errors: list[BaseException] = []

    def make_gather(rank: int):
        seen_round = [0]

        def gather(value):
            with lock:
                step = seen_round[0]
                seen_round[0] += 1
                while len(round_values) <= step:
                    round_values.append([{}, threading.Event()])
                slot, done = round_values[step]
                slot[rank] = value
                if len(slot) == 2:
                    round_count[0] = max(round_count[0], step + 1)
                    done.set()
            assert done.wait(5), f"gather deadlock on rank {rank} round {step}"
            return [slot[0], slot[1]]

        return gather

    gpu_mesh = jax.sharding.Mesh(np.array([generation.compile_only_gpus("sm103")[0]]), ("data",))
    stub_rung = Rung((), None, fused=False, xla_defaults=False, narrow=False)

    class _Search(FitSearch):
        def __init__(self, rank: int, pf: compiling.Prefetch[tuple[int, str]]):
            self._rank = rank
            self.ahead = None
            self.mesh = gpu_mesh
            self.contests = Contests(deferred=deferred)
            self.lowered = {}
            self.kernels = {}
            self.executables = CodeBounded()
            self.beside = Beside()
            self.beside.workers = 2
            self.beside.prefetch = pf
            self.gather = make_gather(rank)

        @property
        def timed(self) -> bool:
            return not deviceless

        def rung(self) -> str:
            return "stub-rung"

        def rung_now(self) -> Rung:
            return stub_rung

        def recomputing(self, _start: Rung, _narrow: bool, _ns_group: int | None) -> list[Rung]:
            return [stub_rung] if has_remat else []

        def compiled_options(self, _candidate):
            return None

        def compiled_key(self, _lowered, _options) -> ExecutableKey:
            return exec_key

        def lowered_here(self, split: int, *, companions: bool = True):
            del companions
            self.lowered[(split, self.rung())] = _StubCandidate(low_cpu, low_cpu)

    def worker(rank: int) -> None:
        try:
            with compiling.Prefetch[tuple[int, str]](
                2, compile_one=lambda _l, _o: (submitted.append(rank),
                                               compiling.Attempt(compiled_cpu))[1],
            ) as pf:
                search = _Search(rank, pf)
                if cached[rank]:
                    search.executables.hold(exec_key, compiled_cpu, 0)
                calls = [0]

                def is_compiling() -> bool:
                    calls[0] += 1
                    return True if calls[0] == 1 else compiling_after[rank]

                search.beside_start([1, 2], 0, is_compiling, deferrable=deferrable)
                kept_lowering.append((2, "stub-rung") in search.lowered
                                     and "compiled_beside" not in search.kernels)
                pf.take((2, "stub-rung"), low_cpu, None)
        except BaseException as failure:
            errors.append(failure)

    threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors, errors
    return sorted(submitted), round_count[0], all(kept_lowering)


def test_beside_start_asymmetric_completion_and_cache_vote():
    """Real `FitSearch.beside_start` never invokes collective `_taken` inside a rank-local short-circuit:
    asymmetric completion, asymmetric/symmetric cache votes, and attached-GPU deferred contests (suppressing
    finer compile only when the active walk can defer the split and `recomputing` has a remat alternative,
    keeping explicit-remat and non-deferring `prospective` forecast overlap intact)."""
    assert _beside_start_case((False, True), (False, False))[:2] == ([], 2)
    assert _beside_start_case((True, True), (True, False))[:2] == ([0, 1], 2)
    assert _beside_start_case((True, True), (True, True))[:2] == ([], 2)
    assert _beside_start_case((True, True), (False, False), deferred=True, deviceless=False) == ([], 2, True)
    assert _beside_start_case((True, True), (False, False), deferred=True, deviceless=False,
                              deferrable=False)[:2] == ([0, 1], 2)
    assert _beside_start_case((True, True), (False, False), deferred=True, deviceless=False,
                              has_remat=False)[:2] == ([0, 1], 2)
    assert _beside_start_case((True, True), (False, False), deferred=True, deviceless=True)[:2] == ([0, 1], 2)
