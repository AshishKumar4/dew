"""The evaluation modes a pool's worker serves (tests/multiprocess_worker.py's `MODES`): a scoring round's
contract under each failure it injects (its objective's parts tests/log_writer_worker.py fits too), the rows a
replicated mesh counts once, and the artifacts rank zero alone keeps."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew.data.dataset import Loader
from dew.training import MeshSpec, Trainer
from dew.training.evaluation import Evaluation


class InjectedValueError(ValueError):
    """A failure mode_evaluation_contract injects into a host consumer (a metric, a preview, a tracker), its
    category its class's name, which the report carries in place of its words (row 4506)."""


class InjectedOSError(OSError):
    """A failure mode_evaluation_contract injects into its validation iterator, named as
    `InjectedValueError` is."""


class _EvaluationCase:
    """What mode_evaluation_contract's objective, metric, tracker and data
    read: this rank, the failure the current round injects, and what the
    round recorded."""
    def __init__(self, rank: int):
        self.rank, self.failure = rank, "normal"
        self.events: list = []
        self.closed: list = []


def _evaluation_parts(case: _EvaluationCase):
    """The scoring objective, host metric, tracker and data a round of
    mode_evaluation_contract runs, each failing as `case.failure` says."""
    from dew.artifacts import Representations
    from dew.objectives.base import Aux, Objective

    class Numerical(Objective):
        def fresh_variables(self, key, held):
            return {"params": {"offset": jnp.zeros(())}}

        def loss(self, variables, batch, step):
            return jnp.mean((batch["x"] + variables["params"]["offset"]) ** 2), Aux({})

        def evaluate(self, params, batch, step):
            case.events.append(["score", np.asarray(jax.random.key_data(step.key)).tolist()])
            features = jax.jit(lambda x, key: x + jax.random.normal(key, x.shape))(
                batch["x"], step.key)
            global_artifact = Representations(features=features, labels=batch["x"][:, 0])
            if case.failure in ("deleted_first", "deleted_later", "mismatched_plan"):
                local = jax.device_put(np.ones((3, 1), np.float32), jax.local_devices()[0])
                if case.rank == 0 and case.failure != "mismatched_plan":
                    local.delete()
                local_artifact = Representations(features=local, labels=np.arange(3))
                if case.failure == "mismatched_plan":
                    return local_artifact if case.rank == 0 else global_artifact
                return ((local_artifact, global_artifact) if case.failure == "deleted_first"
                        else (global_artifact, local_artifact))
            if case.failure == "deleted_batch" and case.rank == 0:
                batch["a_metadata"].delete()
            return global_artifact

        def preview(self, params, batch, step, *, scored=None):
            case.events.append(["preview", np.asarray(jax.random.key_data(step.key)).tolist()])
            if case.failure == "deleted_preview":
                local = jax.device_put(np.ones((3, 1), np.float32), jax.local_devices()[0])
                if case.rank == 0:
                    local.delete()
                return Representations(features=local, labels=np.arange(3))
            features = jax.jit(lambda x, key: x + jax.random.normal(key, x.shape))(
                batch["x"], step.key)
            preview = Representations(features=features, labels=batch["x"][:, 0])
            if case.rank == 0 and case.failure == "preview":
                raise InjectedValueError("preview decoding failed")
            return preview

    class Ratio:
        name, reads = "mean", Representations

        def __call__(self, artifact, batch):
            if case.rank != 0:
                raise AssertionError("host metric executed off root")
            if case.failure == "metric":
                raise InjectedValueError("host metric failed")
            values = np.asarray(artifact.features)
            # The real rows alone, in global order: a share that ran out
            # scores none of its copy's rows.
            assert np.array_equal(artifact.labels, np.asarray(batch["x"])[:, 0])
            assert batch["a_metadata"] == 7 and batch["a_python"] == 9
            return float(values.sum()), values.size

        def merge(self, accumulated, contribution):
            return accumulated[0] + contribution[0], accumulated[1] + contribution[1]

        def finalize(self, accumulated):
            if case.failure == "finalize":
                raise InjectedValueError("metric finalization failed")
            return accumulated[0] / accumulated[1]

    class Drawing:
        def log(self, scalars, step):
            if case.failure == "log":
                raise InjectedValueError("tracker logging failed")

        def artifact(self, artifact, step):
            assert case.rank == 0
            if case.failure == "render":
                raise InjectedValueError("tracker rendering failed")
            assert np.shape(artifact.features) == (8, 1)

    batches, validation = _evaluation_data(case)
    return Numerical, Ratio, Drawing, batches, validation


def _evaluation_data(case: _EvaluationCase):
    """The validation iterator and its failure lifecycle, separate from consumers."""
    def batches():
        try:
            count = 0 if case.failure == "empty" else (
                1 if case.failure == "next" or (case.rank == 0 and case.failure == "uneven") else 2)
            for index in range(count):
                if case.failure == "preview_only" and index:
                    raise OSError("unrequested validation tail was read")
                yield {"a_metadata": np.asarray(7), "a_python": 9,
                       "x": np.arange(case.rank * 4, (case.rank + 1) * 4, dtype=np.float32)[:, None]}
            if case.failure == "next" and case.rank == 1:
                raise InjectedOSError("iterator next failed")
        finally:
            case.closed.append(case.failure)

    def validation():
        if case.failure == "no_consumer":
            raise OSError("validation opened without a consumer")
        if case.failure == "construct" and case.rank == 1:
            raise InjectedOSError("iterator construction failed")
        return batches()

    return batches, validation


def mode_evaluation_contract(args) -> dict:
    """Tiny all-rank numerical scoring with root-only metrics and previews."""
    rank = jax.process_index()
    case = _EvaluationCase(rank)
    events, closed = case.events, case.closed
    Numerical, Ratio, Drawing, batches, validation = _evaluation_parts(case)

    objective = Numerical()
    placed = Trainer(objective, optax.sgd(.01), key=jax.random.key(37))
    state, _, _ = placed.place()
    data = Loader(train=lambda partition: batches(), val=lambda partition: validation(), records=8, batch=8)
    results = {}
    for failure in ("normal", "repeat", "untracked", "preview_only", "uneven", "empty",
                    "no_consumer", "mismatch", "duplicates", "metric", "preview", "finalize",
                    "log", "render", "construct", "next", "deleted_first", "deleted_later",
                    "deleted_batch", "deleted_preview", "mismatched_plan"):
        case.failure = failure
        events.clear()
        trainer = Trainer(objective, optax.sgd(.01), key=jax.random.key(37), mesh=placed.mesh, tracker=(
            Drawing() if rank == 0 and failure not in ("untracked", "no_consumer") else None))
        metric = Ratio()
        if failure == "mismatch" and rank == 1:
            metric.name = "another_metric"
        scoring = () if failure in ("preview_only", "no_consumer") else (metric,)
        if failure == "duplicates" and rank == 0:
            scoring = (metric, metric)
        try:
            result = Evaluation.run(objective, state.variables, data.val, metrics=scoring, key=state.key,
                              step=state.step, schedule_step=state.microstep,
                              preview=trainer.tracker is not None, mesh=trainer.device_mesh)
            result._report(trainer._display, trainer.tracker)
            results[failure] = {"scores": result.scalars, "events": list(events)}
        except (ValueError, RuntimeError, OSError) as error:
            # Its category, and whether this rank raised it itself, which a phase agreement notes
            # (`dew._coordination._agree`), where a peer raises the agreement's own (row 4506).
            results[failure] = {"error": type(error).__name__, "own": bool(getattr(error, "__notes__", ())),
                                "events": list(events)}
    return {"results": results, "closed": closed}


def mode_evaluation_replicas(args) -> dict:
    """Record counts follow logical rows rather than sequence/stage replicas."""
    from dew.artifacts import Representations
    from dew.objectives.base import Aux, Objective

    class Rows(Objective):
        def fresh_variables(self, key, held):
            return {"params": {"offset": jnp.zeros(())}}

        def loss(self, variables, batch, step):
            return variables["params"]["offset"] ** 2, Aux({})

        def evaluate(self, params, batch, step):
            return Representations(features=batch["x"], labels=batch["x"][:, 0])

    class Count:
        name, reads = "count", Representations

        def __call__(self, artifact, batch):
            assert batch["a_metadata"] == 7 and batch["a_python"] == 9
            return len(artifact.features)

        def merge(self, accumulated, contribution):
            return accumulated + contribution

        def finalize(self, accumulated):
            return float(accumulated)

    mesh = MeshSpec(stage=2) if args.name == "stage" else MeshSpec(sequence=2)
    trainer = Trainer(Rows(), optax.sgd(.01), mesh=mesh, key=jax.random.key(0))
    state, _, _ = trainer.place()
    batch = {"a_metadata": np.asarray(7), "a_python": 9,
             "x": np.arange(3, dtype=np.float32)[:, None]}
    data = Loader(
        train=lambda partition: iter([batch]), val=lambda partition: iter([batch]), records=3, batch=3
    )
    measured = Evaluation.run(trainer.objective, state.variables, data.val, metrics=(Count(),),
                        key=state.key, mesh=trainer.device_mesh).scalars
    unconsumed = Evaluation.run(trainer.objective, state.variables, data.val, key=state.key,
                          mesh=trainer.device_mesh).scalars
    return {"measured": measured, "no_consumer": unconsumed}


def mode_evaluation_kept(args) -> dict:
    """Only rank zero requests artifacts, including for the evaluation warmed during fit."""
    from dew.artifacts import Representations
    from dew.objectives.base import Aux, Objective
    from dew.telemetry.compiles import Compiles

    class Kept(Objective):
        """A loss of the rows' distance from a centre, scoring each batch's rows as artifacts."""

        def fresh_variables(self, key, held):
            return {"params": {"centre": jnp.zeros(())}}

        def loss(self, variables, batch, step):
            return self.row_mean(jnp.abs(batch["x"] - variables["params"]["centre"]), batch), Aux({})

        def evaluate(self, params, batch, step):
            return Representations(features=batch["x"], labels=batch["x"][:, 0])

    trainer = Trainer(Kept(), optax.sgd(.01), key=jax.random.key(0))
    state, _, _ = trainer.place()
    batch = {"x": np.arange(4, dtype=np.float32)[:, None]}
    data = Loader(train=lambda _: iter([batch] * 3), val=lambda _: iter([batch]), records=24, batch=8)
    kept = Path(args.run_dir) / "kept"

    class Combined(Kept):
        def _validation_scores(self, params, batch, step):
            return self.loss(params, batch, step)[0], self.evaluate(params, batch, step)

    live = Path(args.run_dir) / "live"
    root = jax.process_index() == 0
    with Compiles("_summed") as summed:
        Trainer(Combined(), optax.sgd(.01), key=0).fit(
            data, steps=3, eval_every=2, scored_to=live if root else None)
        assert not summed.count
        result = Evaluation.run(trainer.objective, state.variables, lambda _: iter([batch, batch]),
                                key=state.key, loss=True, scored_to=kept if root else None,
                                mesh=trainer.device_mesh)
    assert summed.count == 1
    written = sorted(path.name for path in kept.iterdir())
    assert sorted(path.name for path in (live / "step-2").iterdir()) == written[:1]
    return {"scores": result.scalars, "written": written}


EVALUATION_MODES = {"evaluation_contract": mode_evaluation_contract,
                    "evaluation_replicas": mode_evaluation_replicas, "evaluation_kept": mode_evaluation_kept}
