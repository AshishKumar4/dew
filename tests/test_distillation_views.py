"""A distillation whose batch carries the teacher's own view of its rows (`dew.batch.TEACHER_TEXT`): each
student position paired with a teacher position (`TEACHER_POSITIONS`), the teacher's predictions read there,
through the data chain that forms the views (`dew.data.steps.text.Prefixed`, `Pack.along`), on a mesh, in
the run's FLOPs and across a resumed read (row 19340)."""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from reference_error import assert_rows_near
from test_distillation import scored, step_at, trees_near

from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT, TEXT_KEY
from dew.data.chat import ROLES_KEY
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.sources.memory import Memory
from dew.data.steps.text import Prefixed
from dew.nn import categorical
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.mixers import AttentionMixer
from dew.objectives import DistillationObjective
from dew.objectives.lm import LMObjective


def paired_distillation(tiled: bool, prefix=None) -> tuple[DistillationObjective, dict]:
    """A float32 distillation whose teacher reads up to 16 tokens, its student 8, its student's head tiled
    where `tiled`, its teacher reading the `prefix` it states through layers that read their blocks whole,
    and its drawn parameters."""
    def model(width, **kinds):
        return CausalTransformer(vocab_size=64, emb_features=width, num_layers=2, num_heads=2,
                                 mlp_features=2 * width, max_seq_len=32, dtype=jnp.float32, **kinds)

    reading = {} if prefix is None else {
        "layer_types": ("full_attention",) * 2,
        "kinds": {"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}}}
    objective = DistillationObjective(LMObjective(model(32), 8, ema_decay=None),
                                      LMObjective(model(48, **reading), 16, ema_decay=None, prefix=prefix))
    if tiled:
        assert objective.tile_head((4, 64)) is not None
    return objective, nn.unbox(objective.init(jax.random.key(0)))


def prefixed(tokens, contexts, **fields) -> dict[str, np.ndarray]:
    """`tokens`' rows each after its row of `contexts`, the teacher's view (`Prefixed`), batched, each row
    carrying its row of `fields`."""
    rows = [Prefixed(context=tuple(map(int, context))).map(
                {TEXT_KEY: tokens[index], **{name: field[index] for name, field in fields.items()}})
            for index, context in enumerate(contexts)]
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


def drawn(rows: int, context: int, **fields) -> dict[str, np.ndarray]:
    """`rows` of 9 drawn tokens, each after `context` tokens only the teacher reads (`prefixed`)."""
    rng = np.random.default_rng(19340)
    tokens, contexts = (rng.integers(1, 64, (rows, size)).astype(np.int32) for size in (9, context))
    return prefixed(tokens, contexts, **fields)


def paired_kl(objective, params, batch, at=None) -> float:
    """The KL a paired distillation reports, from each model's own prediction: the student's over its tokens,
    the teacher's over its view, read at `at` (each student position's paired teacher position, -1 none, the
    batch's by default), over the student's targets."""
    at = np.asarray(batch[TEACHER_POSITIONS] if at is None else at)[:, :-1]
    roles = f"{TEACHER_TEXT}_roles"
    view = {TEXT_KEY: batch[TEACHER_TEXT], **({ROLES_KEY: batch[roles]} if roles in batch else {})}
    student = objective.student.predict(objective.student_variables(params), {TEXT_KEY: batch[TEXT_KEY]},
                                        step_at(), train=True, logits=True)[2]
    teacher = objective.teacher.predict(objective._teacher_variables(params), view, step_at(), train=False,
                                        logits=True)[2]
    paired = np.take_along_axis(np.asarray(teacher.logits), np.maximum(at, 0)[..., None], axis=1)
    kl = np.asarray(categorical.kl_divergence(student.logits, jnp.asarray(paired)))
    weights = np.asarray(student.weights)
    return float(np.sum(kl * weights * (at >= 0)) / np.sum(weights))


def explicit_mesh(rows: int, columns: int) -> jax.sharding.Mesh:
    return jax.make_mesh((rows, columns), ("fsdp", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:rows * columns])


@pytest.mark.parametrize("tiled", [False, pytest.param(True, marks=pytest.mark.mesh(devices=4))],
                         ids=["whole", "tiled"])
def test_a_teacher_reading_its_own_view_distills_each_student_position_toward_its_paired_one(tiled):
    """The KL reported is the student's predictions against the teacher's at each position's paired one, past
    the context only the teacher reads, over the student's targets, whole or a slice of positions at a time;
    a position paired with none (-1) is taught nothing and counted apart, where the teacher's first position,
    which it reads clamped, would move the KL; a view that is the student's own tokens distills as reading
    them does; and the tiled loss and gradient are one device's on a mesh whose Explicit axes split the rows
    and the positions (`dew.nn.scatter.gather_positions`)."""
    objective, params = paired_distillation(tiled)
    batch = drawn(4, 4)
    places = batch[TEACHER_POSITIONS].copy()
    places[1, 2], places[3, 5] = -1, -1
    batch = {**batch, TEACHER_POSITIONS: places}
    run = jax.jit(lambda params, batch: scored(objective, params, batch))

    (loss, metrics), gradient = run(params, batch)
    kl = paired_kl(objective, params, batch)
    assert_rows_near([[float(metrics["distill/kl"])]], [[kl]], "paired kl", scaled=1e-5)
    counts = [float(metrics[f"distill/teacher_{left_out}"]) for left_out in ("unaligned", "nonfinite")]
    assert counts == [2, 0]
    assert paired_kl(objective, params, batch, np.maximum(places, 0)) != kl
    alone = {TEXT_KEY: batch[TEXT_KEY]}
    ((read, _), learned), ((viewed, _), taught) = (run(params, given) for given in (
        alone, {**alone, TEACHER_TEXT: batch[TEXT_KEY]}))
    jax.tree.map(np.testing.assert_array_equal, (viewed, taught), (read, learned))
    if tiled:
        mesh = explicit_mesh(2, 2)
        with jax.set_mesh(mesh):
            (split, _), pulled = run(jax.device_put(params, NamedSharding(mesh, P())),
                                     jax.device_put(batch, NamedSharding(mesh, P("fsdp"))))
        trees_near((split, pulled), (loss, gradient), "a paired distillation over two axes", scaled=2e-5)


def reading(chain, steps: int):
    """`chain` read a batch of 2 at a time on this process."""
    loading = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)
    return contextlib.closing(compile(chain.repeat(1).batch(2), read="streamed", steps=steps,
                                      loading=loading).train(DataPartition()))


def test_packed_teacher_views_pair_each_document_with_its_own_through_the_data_chain():
    """Documents each with a context only the teacher reads (`Prefixed`'s `context_field`), packed two to a
    window, the teacher's views along an axis of their own (`Pack.along`): the host admits every window, and
    the KL reported is each document's own, read alone, summed over the windows' targets."""
    rng = np.random.default_rng(1934)
    docs = [{TEXT_KEY: rng.integers(1, 64, size).astype(np.int32),
             "hint": rng.integers(1, 64, hint).astype(np.int32)}
            for size, hint in ((4, 2), (4, 3), (5, 2), (3, 4))]
    with reading(Memory(docs).map(Prefixed(context_field="hint")).pack(
            9, fields=(TEXT_KEY, TEACHER_POSITIONS), along=((TEACHER_TEXT, 16),)), steps=1) as windows:
        batch = next(iter(windows))
    objective, params = paired_distillation(tiled=False)
    objective.admit(batch)
    metrics = scored(objective, params, jax.tree.map(jnp.asarray, batch))[0][1]
    alone = [paired_kl(objective, params, prefixed(doc[TEXT_KEY][None], doc["hint"][None])) for doc in docs]
    mean = np.average(alone, weights=[len(doc[TEXT_KEY]) - 1 for doc in docs])
    assert_rows_near([[float(metrics["distill/kl"])]], [[mean]], "packed paired kl", scaled=1e-5)
