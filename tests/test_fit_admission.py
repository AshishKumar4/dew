"""What a run admits, at one boundary (row 1872, audit TH-07): a configured model is built from its
effective record, and a trainer makes its key only after the process is ready."""

import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, Counting, Regression
from model_support import attending

from dew.data import Loading, Memory
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.objectives.base import Aux
from dew.objectives.supervised import Supervised
from dew.training import Trainer
from dew.training.observe import Observe


def _update_of_two_calls(objective, optimizer):
    """A custom step (`Trainer(step=)`) that owns its clocks: an update of two calls, committed at the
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
                          step=_update_of_two_calls)
        return trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=10,
                           max_tokens=tokens)

    update = 2 * 3 * BATCH
    state = fitted(update + 1)
    assert (int(state.step), int(state.updates)) == (4, 2), state.step
    state = fitted(2 * update + 1)
    assert (int(state.step), int(state.updates)) == (6, 3), state.step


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
                          layout=Layout(min_shard=TINY_SHARD,
                                        host=("ema",) if average == "host" else ()))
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
