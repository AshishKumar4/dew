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
from dew.data.chat import ROLES_KEY, Role
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.plan import PlanChanged
from dew.data.sources.memory import Memory
from dew.data.steps.text import Prefixed
from dew.layout import coordinates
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


def packed_views() -> dict[str, np.ndarray]:
    """Two rows of two packed documents, the second's first token the first's last, each view a context token
    before its document's (`Pack.along`)."""
    rows = np.ones((2, 1), np.int32)
    return {TEXT_KEY: rows * [10, 11, 12, 13, 13, 20, 21, 22, 23, 24],
            "text_coordinates": coordinates(
                segments=rows * ([1] * 4 + [2] * 6), positions=rows * [*range(4), *range(6)], max_segments=10,
                right_padded=True, xp=np),
            TEACHER_TEXT: rows * [1, 10, 11, 12, 13, 2, 13, 20, 21, 22, 23, 24],
            f"{TEACHER_TEXT}_segment_ids": rows * ([1] * 5 + [2] * 7),
            f"{TEACHER_TEXT}_positions": rows * [*range(5), *range(7)],
            TEACHER_POSITIONS: rows * [1, 2, 3, 4, 1, 2, 3, 4, 5, 6]}


@pytest.mark.parametrize("mesh", [(1, 1), pytest.param((2, 2), marks=pytest.mark.mesh(devices=4))],
                         ids=["one device", "rows and positions split"])
@pytest.mark.parametrize("packed", [False, True], ids=["a view a row", "packed"])
def test_a_view_is_admitted_only_where_each_pair_predicts_its_students_target(packed, mesh):
    """The host's admission (`DistillationObjective.admit`) and the step's own (`admit_device`, row 19426: it
    read the student's verdict alone), its operands split over an Explicit sequence axis among them (rows
    19484, 19498: refused to trace), refuse a pair whose teacher position's next token is not the student's
    target, one past its own document's view though the next token there is (row 19460) and one past the
    view's end, and read no position paired with none; and refuse a teacher-only prefix id past the teacher's
    table, as the teacher's host admission does (row 19675: the step read the pairing alone)."""
    if packed:
        batch = packed_views()
        places = [([1, 2, 3, 4], True), ([1, 3, 3, 4], False), ([1, 2, 5, 4], False), ([30, 2, 3, 4], False)]
        cases = [({TEACHER_POSITIONS: np.tile(np.int32([*first, 1, 2, 3, 4, 5, 6]), (2, 1))}, admitted)
                 for first, admitted in places]
    else:
        batch = drawn(2, 3)
        wrong, outside = batch[TEACHER_TEXT].copy(), batch[TEACHER_TEXT].copy()
        unread = batch[TEACHER_POSITIONS].copy()
        wrong[1, 3 + 6], unread[1, 5], outside[0, 0] = wrong[1, 3 + 6] % 63 + 1, -1, 1 << 20
        cases = [({}, True), ({TEACHER_TEXT: wrong}, False),
                 ({TEACHER_TEXT: wrong, TEACHER_POSITIONS: unread}, True), ({TEACHER_TEXT: outside}, False)]
    objective, _ = paired_distillation(tiled=False)
    devices = explicit_mesh(*mesh)

    def placed(leaf):
        split = P("fsdp", "sequence") if np.ndim(leaf) == 2 and np.shape(leaf)[1] % 2 == 0 else P("fsdp")
        return jax.device_put(leaf, NamedSharding(devices, split))

    verdict = jax.jit(objective.admit_device)
    for changes, admitted in cases:
        given = {**batch, **changes}
        with contextlib.nullcontext() if admitted else pytest.raises(ValueError):
            objective.admit(given)
        with jax.set_mesh(devices):
            assert bool(verdict(jax.tree.map(placed, given))) is admitted, changes


def test_a_teacher_reading_its_prompt_by_its_roles_reads_its_own_views():
    """A teacher that reads its prompt by its tokens' roles (`LMObjective(prefix="prompt")`) reads them off
    its own view of records carrying theirs, the context's an instruction's (row 19441: the view carried its
    tokens alone, which the teacher refused)."""
    objective, params = paired_distillation(tiled=False, prefix="prompt")
    roles = np.tile(np.where(np.arange(9) < 4, Role.USER, Role.ASSISTANT).astype(np.int32), (2, 1))
    batch = drawn(2, 3, **{ROLES_KEY: roles})
    np.testing.assert_array_equal(batch[f"{TEACHER_TEXT}_roles"],
                                  np.concatenate([np.full((2, 3), Role.SYSTEM), roles], axis=1))
    objective.admit(batch)
    metrics = scored(objective, params, batch)[0][1]
    assert_rows_near([[float(metrics["distill/kl"])]], [[paired_kl(objective, params, batch)]],
                     "prompt-read kl", scaled=1e-5)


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


def test_a_distillations_flops_count_its_teachers_own_view():
    """A context before the student's tokens adds to the teacher's forward, the student's over its own."""
    objective, _ = paired_distillation(tiled=False)
    batch = drawn(2, 4)
    student = objective.student.training_flops(None, {TEXT_KEY: batch[TEXT_KEY]})
    teacher, short = (objective.teacher.model_flops(None, {TEXT_KEY: batch[name]})
                      for name in (TEACHER_TEXT, TEXT_KEY))
    counted = student + teacher + 3 * objective._projected_flops(batch)
    assert_rows_near([[objective.training_flops(None, batch)]], [[counted]], "paired flops", scaled=1e-9)
    assert teacher > short


def test_a_read_resumed_under_another_teacher_view_is_refused():
    """A read's position saved under one context of the teacher's view is refused by a read under another
    (`PlanChanged`), whose rows are not the ones the saved read would go on to."""
    docs = Memory([{TEXT_KEY: np.arange(index, index + 9, dtype=np.int32)} for index in range(1, 9)])
    with reading(docs.map(Prefixed(context=(1, 2))), steps=2) as first:
        next(iter(first))
        saved = first.get_state()
    with reading(docs.map(Prefixed(context=(3,))), steps=2) as other, pytest.raises(PlanChanged):
        other.set_state(saved)
