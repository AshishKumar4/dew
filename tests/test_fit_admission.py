"""What a run admits, at one boundary (row 1872, audit TH-07): a configured model is built from its
effective record, and a trainer makes its key only after the process is ready."""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, Counting, Regression
from model_support import attending
from recording import RecordingTracker

from dew.data import Loading, Memory
from dew.data.dataset import Loader
from dew.data.pipeline import DeviceStep, Pipeline
from dew.distributed.batches import shard_batch
from dew.inputs import Field, InputSpec
from dew.objectives.base import Aux
from dew.objectives.supervised import Supervised
from dew.training import Trainer, TrainerAdvanced
from dew.training.compiler import host_admitted
from dew.training.contest import dropped, kept_of
from dew.training.observe import Observe

ROOT = Path(__file__).resolve().parents[1]


KEYED = """
import json
import optax
from dew._devices import backend_open
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.training import Trainer
from dew.training.observe import Observe

model = models.build("causal_transformer", vocab_size=16, emb_features=8, num_layers=1, num_heads=2,
                     mlp_features=16, max_seq_len=8)
trainer = Trainer(LMObjective(model, 8), optax.sgd(0.1), key=3)
built = backend_open()
key = trainer.key
print(json.dumps({"built": built, "read": backend_open()}))
"""
"""A fresh process that builds a trainer from a seed, then reads its key."""


class _EvenAdmitted(Regression):
    """`Regression` admitting only the batches whose rows say they are an even one (`Counting`'s `index`), a
    check the step makes on each batch (`Objective.clocked_admission`)."""

    @property
    def clocked_admission(self):
        return lambda batch, updates: batch["index"][0] % 2 == 0


class _Admitted(Regression):
    """`Regression` checking each batch it trains on and admitting every one, as a run that trains admits
    only the batches it may (a refused one ends it)."""

    @property
    def clocked_admission(self):
        return lambda batch, updates: batch["index"][0] >= 0


def _own_update(objective, optimizer):
    """A custom step (`TrainerAdvanced.step`) whose every call is its own update, its loss its batch's
    mean."""
    del objective, optimizer

    def step(state, batch):
        stepped = state.replace(microstep=state.microstep + 1, updates=state.updates + 1)
        return stepped, jnp.mean(batch["x"]), Aux({})
    return step


def _counted_batch(trainer: Trainer, rows: int, position: int) -> dict:
    """A batch of `rows` rows read at `position`, each row counting 3 real tokens (`dew.batch.TOKENS`), placed
    on `trainer`'s mesh."""
    from dew.batch import TOKENS

    x = np.random.default_rng(position).normal(size=(rows, FEATURES)).astype(np.float32)
    held = np.stack([np.full(rows, 3, np.uint32), np.zeros(rows, np.uint32)], axis=1)
    given = {"x": x, "y": 2 * x[:, :2], "index": np.full((rows,), position), TOKENS: held}
    return shard_batch(trainer.device_mesh, given)


def _update_of_two_calls(objective, optimizer):
    """A custom step (`TrainerAdvanced.step`) that owns its clocks: an update of two calls, committed at the
    second, which alone advances its state's `updates`."""
    del objective, optimizer

    def step(state, batch):
        microstep = state.microstep + 1
        closes = (microstep % 2 == 0).astype(state.updates.dtype)
        stepped = state.replace(microstep=microstep, updates=state.updates + closes)
        return stepped, jnp.mean(batch["x"]), Aux({})
    return step


class _CountedRegression(Regression):
    """`Regression` counting three real tokens a row (`Objective.counts_tokens`), its calls judged by no
    device verdict (`Objective.admit_device`)."""

    counts_tokens = True

    def scored_tokens(self, batch):
        return np.full(len(batch["x"]), 3, np.int64)


class _CountedAdmitted(_CountedRegression):
    """`_CountedRegression`, every call admitted by a device verdict (`Objective.clocked_admission`)."""

    @property
    def clocked_admission(self):
        return lambda batch, updates: batch["index"][0] >= 0


@pytest.mark.parametrize("objective", [_CountedRegression, _CountedAdmitted], ids=["unjudged", "admitted"])
def test_a_custom_steps_token_budget_ends_its_fit_at_the_update_reaching_it_and_its_resume_counts_on(
        tmp_path, objective):
    """A custom step whose update is two calls (`_update_of_two_calls`), each row three real tokens, fit to a
    budget a token past one update's, then resumed to a token past two: each fit ends at the call whose
    update reaches its budget, its tokens committed as each update commits, never mid-update, whether or not a
    device verdict judges its calls (row 21656: unjudged, its calls stated no commit, each charged its tokens
    as it ran, and the budget ended the fit at an update's first call)."""
    from dew.checkpoints import Checkpoints

    def fitted(tokens: int):
        trainer = Trainer(objective(), optax.sgd(0.1), key=jax.random.key(0),
                          checkpoints=Checkpoints(str(tmp_path / "run")),
                          advanced=TrainerAdvanced(step=_update_of_two_calls))
        return trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=10,
                           max_tokens=tokens)

    update = 2 * 3 * BATCH
    state = fitted(update + 1)
    assert (int(state.step), int(state.updates)) == (4, 2), state.step
    state = fitted(2 * update + 1)
    assert (int(state.step), int(state.updates)) == (6, 3), state.step


def test_a_custom_steps_admitted_calls_commit_the_updates_its_state_counts_and_keep_every_contested_call(
        monkeypatch):
    """A custom step whose update is two calls, committed at the second (`_update_of_two_calls`), every
    batch admitted, contested by two plans that each run it: each call states the commits its state counts
    past the state it read, none at the first of an update and one at its second, the update's real tokens,
    both its batches', committed at its second call alone, the first's held waiting in the state till then
    (`TrainState.deferred`), and its attempt kept (`Committed.kept`), so the contest drops none of its calls
    and times every one (row 21597: every admitted call stated a commit, two for each update and its tokens
    twice; its review: a call that committed none was read as a window dropped; row 21618: a call stated its
    tokens committed before its update was, which a token budget ended a run at)."""
    from test_contest import _Compiled, _held, _noted

    from dew.training import contest as contests
    from dew.training.contest import Contest, Contestant

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(contests, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    trainer = Trainer(_Admitted(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=None,
                      advanced=TrainerAdvanced(step=_update_of_two_calls))
    rows = BATCH * jax.device_count()

    def batch(position: int) -> dict:
        return _counted_batch(trainer, rows, position)

    state = trainer.place()[0]
    step, read = trainer.compile(state, batch(0)), []

    def timed(seconds: float):
        def stepping(state, batch, /, sampled: bool = False):
            clock.now += seconds
            stepped = step(state, batch, sampled=sampled)
            read.append((stepped[-1], np.asarray(stepped[0].deferred).tolist()))
            return stepped
        return stepping

    plans = tuple(Contestant(_Compiled(name), timed(seconds), 1, 1, name)
                  for name, seconds in (("plan", 2.0), ("challenger", 1.0)))
    contest = Contest(plans, _noted([]), lambda state, window: (state, None), apart=False)
    _held(contest, 2)
    at = []
    with host_admitted():
        for position in range(4):
            state, *_ = contest(state, batch(position))
            at.append(contest.at)
    assert [int(each.count) for each, _ in read] == [0, 1, 0, 1] and int(state.updates) == 2, read
    update = [[0, 0], [2 * 3 * rows, 0]] * 2
    assert [np.asarray(each.tokens).tolist() for each, _ in read] == update, read
    assert [waiting for _, waiting in read] == [[3 * rows, 0], [0, 0]] * 2, read
    assert not any(dropped(kept_of(each)) for each, _ in read) and at == [1, 2, 3, 4], at


@pytest.mark.parametrize("kept", ["earlier", "current"])
def test_a_restored_custom_steps_calls_charge_their_tokens_as_the_checkpoint_kept_them(tmp_path, kept):
    """A custom step whose update is two calls (`_update_of_two_calls`), every batch admitted, resumed from a
    checkpoint of its state: one an earlier Dew wrote, which kept no tokens waiting (`TrainState.deferred`),
    reads on charging each call's tokens as it runs, as it was kept (`earlier`); one this Dew wrote charges
    an update's tokens, both its batches', at the call that commits it (`current`). Neither is refused, and
    neither charges a batch twice (row 21618's review: a restored state without the record was refused)."""
    from dew.checkpoints import Checkpoints

    def trainer() -> Trainer:
        return Trainer(_Admitted(), optax.sgd(0.1), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(tmp_path / "run")),
                       advanced=TrainerAdvanced(step=_update_of_two_calls))

    rows = BATCH * jax.device_count()
    first = trainer()
    state = first.place()[0]
    saved = dataclasses.replace(state, step=state.step + 1)
    saved = dataclasses.replace(saved, deferred=None) if kept == "earlier" else saved
    first.checkpoints.save(1, saved)
    first.checkpoints.wait()
    resumed = trainer()
    state = resumed.place()[0]
    assert (state.deferred is None) == (kept == "earlier"), state.deferred

    def batch(position: int) -> dict:
        return _counted_batch(resumed, rows, position)

    step, charged = resumed.compile(state, batch(0)), []
    with host_admitted():
        for position in range(2):
            state, *_, committed = step(state, batch(position))
            charged.append((int(committed.count), np.asarray(committed.tokens).tolist()))
    each = [3 * rows, 0]
    expected = [(0, each), (1, each)] if kept == "earlier" else [(0, [0, 0]), (1, [6 * rows, 0])]
    assert charged == expected, charged


def test_a_custom_steps_admitted_call_commits_its_own_update_and_states_no_gradient_norm():
    """A custom step (`TrainerAdvanced(step=)`) whose objective admits only its even batches: an admitted call
    commits its own update and states no gradient norm, which a contest reads as no window dropped; a refused
    one commits none, its state as it was; and a run of such calls, each admitted, logs no gradient norm
    (row 21525: every call stated no commit, which a contest read as a window dropped and the run's counts
    as none)."""
    trainer = Trainer(_EvenAdmitted(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=None,
                      advanced=TrainerAdvanced(step=_own_update))
    rows = BATCH * jax.device_count()

    def batch(position: int) -> dict:
        x = np.random.default_rng(position).normal(size=(rows, FEATURES)).astype(np.float32)
        return shard_batch(trainer.device_mesh,
                           {"x": x, "y": 2 * x[:, :2], "index": np.full((rows,), position)})

    state = trainer.place()[0]
    step, read = trainer.compile(state, batch(0)), []
    # Called as a fit calls it, its batch admitted on the host already, so the step's own verdict decides.
    with host_admitted():
        for position in range(4):
            state, *_, committed = step(state, batch(position))
            read.append((int(committed.count), committed.norm, bool(committed.admitted),
                         dropped(kept_of(committed))))
    assert read == [(1, None, True, False), (0, None, False, True)] * 2 and int(state.updates) == 2, read
    tracker = RecordingTracker()
    Trainer(_Admitted(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=None, tracker=tracker,
            advanced=TrainerAdvanced(step=_own_update)).fit(
        Loader(lambda partition: Counting(rows), None, None, rows), steps=4, log_every=1)
    logged = [scalars for _, scalars in tracker.scalars if "train/loss" in scalars]
    assert logged and not any("train/grad_norm" in scalars for scalars in logged), logged


def test_a_trainer_opens_no_backend_until_its_key_is_read():
    """XLA reads its flags and compilation cache as JAX opens its backend, which `fit` readies first:
    a trainer built from a seed leaves the backend closed, and its key is made when first read
    (AT-09). Before, the constructor made the key and opened the backend."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"),
                                                                     os.environ.get("PYTHONPATH"))))}
    done = subprocess.run([sys.executable, "-c", KEYED], capture_output=True, text=True, env=env, cwd=ROOT,
                          check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"built": False, "read": True}


@attending("reference")
@pytest.mark.parametrize("metric", ["mean", "own"])
@pytest.mark.parametrize("eval_every", [None, 2], ids=["at-the-end", "midway"])
def test_a_validation_split_holding_no_field_its_metric_reads_is_refused_before_the_run_trains(eval_every,
                                                                                                metric):
    """Missing captions refuse both end-only and periodic evaluations before training compiles."""
    from dew.artifacts import TokenScores
    from dew.eval.common import Mean
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    tokens = np.tile(np.asarray([[0, 1, 2, 3, 0]], np.int32), (8, 1))
    rows = Memory({"text": tokens}).read("memory").loading(Loading(workers=0, threads=1, read_buffer=1))
    model = CausalTransformer(vocab_size=4, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=4)
    class Captions:
        """A metric of a user's own, no `Mean`, that reads the captions beside its scores (`Metric`'s
        `fields`), as FID reads its reference images: the captions it was handed, counted."""

        name, reads, fields = "captions", TokenScores, ("caption",)

        def __call__(self, scores, batch) -> int:
            return len(batch["caption"])

        def merge(self, accumulated: int, contribution: int) -> int:
            return accumulated + contribution

        def finalize(self, accumulated: int) -> float:
            return float(accumulated)

    captioned = Captions() if metric == "own" else Mean(
        lambda scores, batch: [len(caption) for caption in batch["caption"]], name="captioned",
        better="higher", reads=TokenScores, fields=("caption",))
    stepped = Observe(1, lambda state: int(state.step))
    trainer = Trainer(LMObjective(model, seq_len=4, ema_decay=None), optax.adam(.05), key=0)
    with pytest.raises(ValueError):
        trainer.fit(rows.shuffle().repeat().batch(8), steps=4, log_every=1, eval_every=eval_every,
                    metrics=[captioned], validation=rows.batch(8), observe=stepped)
    assert stepped.values == [] and trainer.executable is None


@dataclasses.dataclass(frozen=True)
class Narrowing:
    """A step that states each row's `aux` holds three values (`Declares`) and, from the row `after` on,
    hands two: a step that broke the shape its chain fixes."""

    after: int

    def declared(self, facts):
        from dew.data.facts import shaped

        return shaped(facts, "aux", [3])

    def __call__(self, row):
        return {**row, "aux": row["aux"][:2]} if int(row["i"]) >= self.after else row


def test_a_batch_breaking_a_field_shape_its_chain_fixes_is_refused_before_it_is_placed():
    """A chain that fixes each row's `aux` at three values (`Loader.fields`) and hands its second step rows of
    two is refused at that batch, on its host before it is placed (row 9017: only its rows were held to the
    loader, and the step compiled again for the new shape); one that hands what it states trains on."""
    rows = 2 * jax.device_count()
    columns = {"x": np.ones((4 * rows, 8), np.float32), "y": np.zeros((4 * rows, 4), np.float32),
               "aux": np.ones((4 * rows, 3), np.float32), "i": np.arange(4 * rows, dtype=np.int32)}

    def fit(after: int):
        chain = Pipeline(Memory(columns)).map(Narrowing(after), identity="narrowing@1").repeat().batch(rows)
        objective = Supervised(nn.Dense(4), lambda outputs, batch: (outputs - batch["y"]) ** 2, inputs="x")
        return Trainer(objective, optax.sgd(0.1), key=jax.random.key(0)).fit(chain, steps=3, log_every=100)

    with pytest.raises(ValueError):
        fit(after=rows)
    assert int(fit(after=8 * rows).step) == 3


class Cropped(DeviceStep):
    """A device step that keeps each row's first four `x` values, and says so (`Declares`)."""

    def declared(self, facts):
        from dew.data.facts import shaped

        return shaped(facts, "x", [4])

    def __call__(self, batch):
        return {**batch, "x": batch["x"][:, :4]}


def test_a_device_steps_shape_is_no_shape_its_host_batch_is_held_to():
    """A chain whose device step crops each row's `x` from eight values to four hands its host batch at
    eight, which the step crops after the host's check: the host batch is held to the shapes of what it
    holds, no device step's (row 9533: refused at the shape the device step would make)."""
    rows = 2 * jax.device_count()
    columns = {"x": np.ones((4 * rows, 8), np.float32), "y": np.zeros((4 * rows, 4), np.float32)}
    chain = Pipeline(Memory(columns)).repeat().batch(rows).map(Cropped())
    objective = Supervised(nn.Dense(4), lambda outputs, batch: (outputs - batch["y"]) ** 2, inputs="x")
    assert int(Trainer(objective, optax.sgd(0.1), key=jax.random.key(0)).fit(chain, steps=2,
                                                                             log_every=100).step) == 2


def test_a_split_steps_device_steps_trace_once_for_all_its_parts():
    """A step read in four microbatches transforms them on the device in one body mapped over its parts
    (`_candidates.prepare_split_batch`): its device step traced once, where it traced once a part for the
    plan and again for the lowering; each part its own rows transformed, and the step admitted only where
    every part is (`Objective.admit_device`)."""
    import jax.numpy as jnp

    from dew.training._candidates import prepare_split_batch

    traced = []

    class Doubled(DeviceStep):
        def __call__(self, batch):
            traced.append(batch["text"].shape)
            return {**batch, "text": batch["text"] * 2}

    class Below:
        def admit_device(self, batch):
            return jnp.all(batch["text"] >= 0)

        def admit_at(self, batch, updates, prior):
            return prior & jnp.all(batch["text"] < updates)

    rows = np.arange(32, dtype=np.int32).reshape(8, 4)
    prepared, admitted = prepare_split_batch((Doubled(),), Below(), {"text": jnp.asarray(rows)}, 64, 4)
    assert traced == [(2, 4)] and bool(admitted), traced
    assert [np.asarray(part["text"]).tolist() for part in prepared] == [
        (rows[index::4] * 2).tolist() for index in range(4)]
    # The last part's last row doubles to 62: below 62 none of the step is admitted.
    assert not bool(prepare_split_batch((Doubled(),), Below(), {"text": jnp.asarray(rows)}, 62, 4)[1])


def test_a_stream_with_no_batch_ends_its_run_where_it_starts_its_final_checkpoint_written(tmp_path):
    """A finite stream that holds no batch, on every process, ends its run at step 0 as its length would,
    its state the one it started from and its final checkpoint written, where its objective declares the
    input it reads (row 9068: refused at step 0); one that reads its input's shape off its first batch is
    refused, as there is none to read it off."""
    from dew.checkpoints import Checkpoints

    rows = 2 * jax.device_count()
    empty = Loader(lambda partition: iter(()), None, batch=rows, records=None)
    declared = Supervised(nn.Dense(4), lambda outputs, batch: (outputs - batch["y"]) ** 2,
                          inputs=InputSpec(Field("x", (8,))))
    trainer = Trainer(declared, optax.sgd(0.1), key=jax.random.key(0), checkpoints=Checkpoints(str(tmp_path)))
    assert int(trainer.fit(empty, steps=5, log_every=100).step) == 0
    assert trainer.checkpoints.latest == 0
    named = Supervised(nn.Dense(4), lambda outputs, batch: (outputs - batch["y"]) ** 2, inputs="x")
    with pytest.raises(ValueError):
        Trainer(named, optax.sgd(0.1), key=jax.random.key(0)).fit(empty, steps=5, log_every=100)


@pytest.mark.parametrize("average", [None, "device", "host"])
def test_a_step_built_with_its_evaluations_needs_their_room_beside_the_state_once(tmp_path, monkeypatch,
                                                                                average):
    """A fit compiled ahead that evaluates midway states a need admitting each of its evaluation's programs
    beside the state its run holds while it scores, the weights it scores by counted once where the state
    holds them on the device (row 8710: the need admitted every program compiled beside the step with nothing
    beside it, so a GPU admitted at it ran out of memory at an evaluation of batches larger than its step's,
    where the run's own admission refused it; then it counted the weights twice, beside the state and among
    the evaluation's arguments, and refused a GPU the evaluation fitted). A model 1024 wide, its state
    outweighing its step's other bytes: an evaluation of 4 times its step's rows fits where its step does and
    adds nothing to the need (its weights counted twice, 27 MB more); one of 256 times is scored a training
    microbatch at a time (`Evaluator.microbatch`), its programs those one of 4 times compiles, and its need
    theirs.
    With an average the objective keeps (`EMASpec`), the evaluation scores by it: kept on the device, it is
    the state's; kept in host memory
    (`Layout(host=("ema",))`), the evaluation fetches it beside the live variables, new bytes the need admits
    in full (its review: a fetched average read as the state's). The run holds a frozen leaf of 32 MiB that
    neither its step nor its evaluations read, which XLA drops from both programs' arguments: each
    evaluation is admitted at the need beside the state a device holds, placed apart from any program, the
    leaf among it (its review: a need read off the step's arguments left it out)."""
    import jax.numpy as jnp
    from model_support import TINY_DECODER
    from test_compile_ahead import BATCH, SEQ_LEN, TINY_SHARD, VOCAB, gpus
    from token_support import token_rows

    from dew.batch import FROZEN
    from dew.distributed.placement import placed_bytes, placed_shapes
    from dew.objectives.base import EMASpec
    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Layout, MeshSpec
    from dew.training.ahead import compile_ahead, stand_in_gpus
    from dew.training.memory import admitted

    SPARE = 2 ** 23

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)

    def built(scale: int | None):
        model = models.build("causal_transformer", vocab_size=VOCAB, **{**TINY_DECODER, "emb_features": 1024},
                             num_kv_heads=2)
        objective = LMObjective(model, SEQ_LEN)
        # A frozen leaf the run holds that neither its step nor its evaluations read: XLA drops it from both
        # programs' arguments, the devices hold it all the same (its review: a need from the step's arguments
        # left it out).
        drawn = objective.init(jax.random.key(0))
        objective.variables = {**drawn, FROZEN: {"spare": jnp.zeros((SPARE,), jnp.float32)}}
        if average is not None:
            objective.ema = EMASpec(decay=optax.constant_schedule(0.9))
        trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0),
                          mesh=MeshSpec().build(gpus("sm90")),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD,
                                                                 host=("ema",) if average == "host" else ())))
        if scale is None:
            return trainer, compile_ahead(trainer, batch)
        scored = scale * BATCH
        validation = {"val": Memory(token_rows(VOCAB, 2 * scored, SEQ_LEN + 1, seed=1)).batch(scored)}
        return trainer, compile_ahead(trainer, batch, fit={"steps": 4, "validation": validation,
                                                           "eval_every": 2})

    _, plain = built(None)
    fourfold = built(4)[1]
    four = fourfold.built.memory
    # A host-kept average is fetched beside the state, which may raise the need past the step's.
    assert four == plain.built.memory if average != "host" else four >= plain.built.memory
    # 256 batches' rows, scored a training microbatch at a time: the programs 4 batches' compile, and their
    # need (before, scored whole, past what the fit's returned unstack holds, which a step's build carries
    # since row 7322).
    evaluator, evaluating = built(256)
    scoring = set(evaluating.starts) - set(plain.starts)
    evaluations = [evaluating.starts[digest].memory for digest in scoring]
    need = evaluating.built.memory
    assert evaluations and scoring == set(fourfold.starts) - set(plain.starts) and need == four, (need, four)
    # The run's state as a device holds it, placed apart from any program (the spare frozen leaf among it,
    # which neither the step nor an evaluation reads, so neither holds it among its arguments), and the
    # weights an evaluation scores by that a device holds in its own memory, none of a host-kept average's,
    # less the spare leaf it reads none of.
    start = evaluator._started()
    placed = placed_shapes(start.abstract, start.shardings)
    device = evaluator.device_mesh.devices.flat[0]
    held = placed_bytes(placed, device=device, memory="device")
    scored = jax.tree_util.tree_flatten_with_path(evaluator.objective._pipeline_weights(placed, None))[0]
    among = (placed_bytes([leaf for _, leaf in scored], device=device, memory="device")
             - placed_bytes([leaf for path, leaf in scored if "spare" in jax.tree_util.keystr(path)],
                            device=device, memory="device"))
    with stand_in_gpus(jax.devices("cpu")[:1], need, share=1.0) as stood:
        for memory in evaluations:
            assert memory is not None
            beside = memory.output - memory.alias + held - among
            room = admitted(stood, memory.argument, beside, memory.temp)
            assert room is not None and room >= 0, (room, memory, held, among)


def test_a_step_whose_temporaries_its_partitioned_pool_holds_once_is_admitted(monkeypatch):
    """A GPU's preallocated pool, spatially partitioned as XLA's default leaves it (its flag stated here, a
    CPU standing in for an H100), admits a step whose temporaries take three fifths of its limit beside
    nothing else: its temporaries are held once, as a step runs them (an L4 ran 24 steps at 85% of its pool
    beside a batch prefetched each step, partitioned or not), and a step past its limit is not admitted."""
    from model_support import memory_limited_to

    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import admitted

    monkeypatch.setenv("XLA_FLAGS", " ".join(
        (os.environ.get("XLA_FLAGS", ""), "--xla_gpu_enable_allocator_spatial_partitioning=true")))
    limit = 2 ** 30
    device = jax.devices("cpu")[0]
    with stand_in_gpus([device], memory_limited_to(limit)):
        held, past = (admitted([device], 0, 0, temporaries) for temporaries in (limit * 3 // 5, limit + 1))
    assert held is not None and held >= 0, held
    assert past is not None and past < 0, past
