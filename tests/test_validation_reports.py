"""A run's validation reports per split what a pass's decisions are (row 2034): its macro F1 over the
classes its questions ask, its Brier score and the count of questions it scored, and, where asked, every
batch's decisions, so a pass's metrics pool exactly offline across batches and splits."""

import numpy as np

from dew.artifacts import Decisions
from dew.decision import MacroF1, ScoredQuestions
from dew.decision.rows import class_id


def drawn(seed: int, rows: int) -> tuple[Decisions, np.ndarray, np.ndarray]:
    """`rows` rows of two questions, `a` over options x, y, z and `b` over x, y (the same keys, other
    classes), some unanswered, with each scored question's predicted and gold class names."""
    rng = np.random.default_rng(seed)
    questions = (("a", ("x", "y", "z")), ("b", ("x", "y")))
    probabilities = rng.dirichlet(np.ones(3), (rows, 2))
    options = np.zeros((rows, 2, 3), bool)
    classes = np.zeros((rows, 2, 3, 2), np.int32)
    for slot, (name, keys) in enumerate(questions):
        options[:, slot, :len(keys)] = True
        classes[:, slot, :len(keys)] = [class_id(name, key) for key in keys]
    probabilities = np.where(options, probabilities, 0.0)
    labels = np.stack([rng.integers(0, 3, rows), rng.integers(0, 2, rows)], axis=1)
    scored = rng.random((rows, 2)) < 0.8
    names = np.array([[f"{name}/{key}" for key in (*keys, "")[:3]] for name, keys in questions])
    real = np.where(options, probabilities, -1.0)
    predicted = np.take_along_axis(names[None].repeat(rows, 0), real.argmax(-1)[..., None], -1)[..., 0]
    gold = np.take_along_axis(names[None].repeat(rows, 0), labels[..., None], -1)[..., 0]
    artifact = Decisions(probabilities=probabilities, options=options, labels=labels,
                         targets=np.eye(3)[labels], ordinal=np.zeros((rows, 2), bool), scored=scored,
                         classes=classes)
    return artifact, predicted[scored], gold[scored]


def test_a_warmed_metric_scores_the_last_partial_batch_without_another_compile():
    import jax
    from reference_error import assert_rows_near

    from dew.decision import Brier
    from dew.nn.kernels.options import collecting
    from dew.telemetry.compiles import executable_only

    metric = Brier()
    batch, _, _ = drawn(9, 9)
    scored = batch.unscored(np.arange(9) >= 5)
    # A run's mesh need not hold the process's first device. Its validation sets the mesh for both.
    with jax.set_mesh(jax.sharding.Mesh(jax.devices()[-1:], ("data",))):
        with collecting():
            metric.metric_programs(jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), batch))
        with executable_only():
            total, count = metric(scored, {})
    active = np.asarray(scored.scored, bool)
    probabilities = np.asarray(scored.probabilities)[active]
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = np.sum((probabilities - np.asarray(scored.targets)[active]) ** 2)
    assert_rows_near([total], [expected], "Brier score of the gathered rows", scaled=1e-6)
    assert count == int(np.sum(active))


def test_a_run_on_part_of_a_host_scores_the_metric_its_warmup_compiled():
    """The metric runs on the device its warmup compiled it for, the run's own, whatever device the
    process lists first."""
    import jax
    import optax
    from affine_run import Answering, dataset, val_batches

    from dew.decision import Brier
    from dew.telemetry.compiles import Compiles
    from dew.training import MeshSpec, Trainer

    trainer = Trainer(Answering(), optax.sgd(1e-3), key=0, mesh=MeshSpec().build(jax.devices()[-1:]))
    with Compiles("_total") as compiles:
        trainer.fit(dataset(val=val_batches(2)), steps=4, eval_every=2, log_every=1, metrics=(Brier(),))
    assert compiles.count == 1, [(program.name, program.thread) for program in compiles.programs]


def test_macro_f1_pools_each_class_over_a_pass_and_keeps_questions_classes_apart():
    """Macro F1 over three batches merged is each class's F1 over the pooled questions, averaged over the
    classes they are or are answered as, two questions' options of the same key two classes; the count
    of scored questions is the pool's."""
    metric, count = MacroF1(), ScoredQuestions()
    batches = [drawn(seed, rows) for seed, rows in ((0, 40), (1, 25), (2, 33))]
    accumulated = metric(batches[0][0], {})
    counted = count(batches[0][0], {})
    for artifact, _, _ in batches[1:]:
        accumulated = metric.merge(accumulated, metric(artifact, {}))
        counted = count.merge(counted, count(artifact, {}))
    predicted = np.concatenate([guess for _, guess, _ in batches])
    gold = np.concatenate([truth for _, _, truth in batches])

    def key(name: str) -> int:
        high, low = class_id(*name.split("/"))
        return (high << 32) | (low & 0xFFFFFFFF)

    # Each class's true and false positives and its misses, counted over the pooled questions.
    pooled = {key(name): [int(np.sum((predicted == name) & (gold == name))),
                          int(np.sum((predicted == name) & (gold != name))),
                          int(np.sum((predicted != name) & (gold == name)))]
              for name in set(predicted) | set(gold)}
    assert {name: counts.tolist() for name, counts in accumulated.items()} == pooled and len(pooled) == 5
    assert metric.finalize(accumulated) == np.mean(
        [2 * true / (2 * true + false + missed) for true, false, missed in accumulated.values()])
    assert count.finalize(counted) == len(gold)
