"""A distillation whose batch carries the teacher's own view of its rows (`dew.batch.TEACHER_TEXT`): each
student position paired with a teacher position (`TEACHER_POSITIONS`), the teacher's predictions read there,
through the data chain that forms the views (`dew.data.steps.text.Prefixed`, `Pack.along`), on a mesh, in
the run's FLOPs and across a resumed read (row 19340)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import assert_rows_near

from dew.batch import TEXT_KEY
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective


def first_step() -> Step:
    """A training step's arguments at its first step, its key fixed."""
    return Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(1), ema=None)


def paired_distillation(tiled: bool, prefix=None) -> tuple[DistillationObjective, dict]:
    """A float32 distillation whose teacher reads up to 16 tokens, its student 8 (`TEACHER_TEXT`'s witnesses
    below), its student's head tiled where `tiled`, its teacher reading the `prefix` it states through
    layers that read their blocks whole, and its drawn parameters."""
    from dew.nn.mixers import AttentionMixer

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


def prefixed_batch(tokens: np.ndarray, contexts: np.ndarray, roles: np.ndarray | None = None) -> dict:
    """`tokens`' rows each after its row of `contexts`, the teacher's view (`Prefixed`), batched, each row
    carrying its row of `roles` where given."""
    from dew.data.chat import ROLES_KEY
    from dew.data.steps.text import Prefixed

    records = ({TEXT_KEY: row} if roles is None else {TEXT_KEY: row, ROLES_KEY: roles[index]}
               for index, row in enumerate(tokens))
    rows = [Prefixed(context=tuple(int(token) for token in context)).map(record)
            for record, context in zip(records, contexts, strict=True)]
    return {name: jnp.asarray(np.stack([row[name] for row in rows])) for name in rows[0]}


def paired_kl(objective, params, batch, at: np.ndarray) -> tuple[float, float]:
    """The KL a paired distillation reports, from each model's own prediction: the student's over its tokens,
    the teacher's over its view, read at `at` (each student position's paired teacher position, -1 none),
    over the student's targets, and the student targets' weight no teacher position is paired with."""
    from dew.batch import TEACHER_TEXT
    from dew.data.chat import ROLES_KEY
    from dew.nn import categorical

    _, _, student = objective.student.predict(objective.student_variables(params),
                                              {TEXT_KEY: batch[TEXT_KEY]}, first_step(), train=True,
                                              logits=True)
    # The teacher's view, its roles where it carries them.
    view = {TEXT_KEY: batch[TEACHER_TEXT], **({ROLES_KEY: batch[f"{TEACHER_TEXT}_roles"]}
                                               if f"{TEACHER_TEXT}_roles" in batch else {})}
    _, _, teacher = objective.teacher.predict(objective._teacher_variables(params), view, first_step(),
                                              train=False, logits=True)
    aligned = at >= 0
    paired = np.take_along_axis(np.asarray(teacher.logits), np.maximum(at, 0)[..., None], axis=1)
    kl = np.asarray(categorical.kl_divergence(student.logits, jnp.asarray(paired)))
    weights = np.asarray(student.weights)
    return float(np.sum(kl * weights * aligned) / np.sum(weights)), float(np.sum(weights * ~aligned))


@pytest.mark.parametrize("tiled", [False, True], ids=["whole", "tiled"])
def test_a_teacher_reading_its_own_view_distills_each_student_position_toward_its_paired_one(tiled):
    """A distillation whose batch carries the teacher's own view of its rows (`TEACHER_TEXT`), a context only
    the teacher reads before the student's tokens (`Prefixed`): the KL it reports is the student's predictions
    against the teacher's at each position's paired one, past the context, over the student's targets, whole
    or a slice of positions at a time; a position paired with none (-1) is taught nothing and counted apart
    (`distill/teacher_unaligned`), its gradient the student's own loss's alone, where reading the teacher's
    first position there would move the KL; and a view that is the student's own tokens, stating no
    positions (each paired with itself), distills exactly as reading them does."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT

    objective, params = paired_distillation(tiled)
    rng = np.random.default_rng(19340)
    tokens = rng.integers(1, 64, (4, 9)).astype(np.int32)
    batch = prefixed_batch(tokens, rng.integers(1, 64, (4, 4)).astype(np.int32))
    places = np.asarray(batch[TEACHER_POSITIONS]).copy()
    places[1, 2], places[3, 5] = -1, -1
    batch = {**batch, TEACHER_POSITIONS: jnp.asarray(places)}

    def run(batch):
        def loss(trainable):
            total, aux = objective.scalar_loss({**params, "params": trainable}, batch, first_step())
            return total, aux.metrics
        return jax.jit(jax.value_and_grad(loss, has_aux=True))(params["params"])

    (_, metrics), _ = run(batch)
    kl, unaligned = paired_kl(objective, params, batch, places[:, :-1])
    assert_rows_near([[float(metrics["distill/kl"])]], [[kl]], "paired kl", scaled=1e-5)
    assert float(metrics["distill/teacher_unaligned"]) == unaligned == 2.0
    assert float(metrics["distill/teacher_nonfinite"]) == 0.0
    # A position paired with none reads the teacher's first position, clamped, which no term takes.
    clamped, _ = paired_kl(objective, params, batch, np.maximum(places[:, :-1], 0))
    assert clamped != kl, (clamped, kl)
    own = {TEXT_KEY: jnp.asarray(tokens), TEACHER_TEXT: jnp.asarray(tokens)}
    (alone, _), learned = run({TEXT_KEY: jnp.asarray(tokens)})
    (viewed, _), taught = run(own)
    np.testing.assert_array_equal(np.asarray(viewed), np.asarray(alone))
    jax.tree.map(np.testing.assert_array_equal, taught, learned)


def test_a_teacher_view_whose_paired_position_predicts_another_token_is_refused_on_the_host_and_device():
    """The host's admission of a batch carrying the teacher's view (`DistillationObjective.admit`) refuses a
    position whose paired teacher position's next token is not the student's target, naming the row and
    position; a position paired with none, or whose target is padding of no document, is not read. A step
    whose `DeviceStep`s pass the host's admission by checks the same in its own (`admit_device`, row 19426:
    it read the student's verdict alone), and refuses a teacher-only prefix id past the teacher's table as
    the teacher's host admission does (row 19675: the step read the pairing alone)."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT

    objective, _ = paired_distillation(tiled=False)
    rng = np.random.default_rng(193400)
    batch = {name: np.asarray(value)
             for name, value in prefixed_batch(rng.integers(1, 64, (2, 9)).astype(np.int32),
                                               rng.integers(1, 64, (2, 3)).astype(np.int32)).items()}
    objective.admit(batch)
    wrong = batch[TEACHER_TEXT].copy()
    wrong[1, 3 + 6] = (wrong[1, 3 + 6] % 63) + 1
    with pytest.raises(ValueError):
        objective.admit({**batch, TEACHER_TEXT: wrong})
    unread = batch[TEACHER_POSITIONS].copy()
    unread[1, 5] = -1
    objective.admit({**batch, TEACHER_TEXT: wrong, TEACHER_POSITIONS: unread})
    outside = batch[TEACHER_TEXT].copy()
    outside[0, 0] = 1 << 20
    with pytest.raises(ValueError):
        objective.admit({**batch, TEACHER_TEXT: outside})
    verdict = jax.jit(objective.admit_device)
    verdicts = [bool(verdict(held)) for held in (batch, {**batch, TEACHER_TEXT: wrong},
                                                 {**batch, TEACHER_TEXT: wrong, TEACHER_POSITIONS: unread},
                                                 {**batch, TEACHER_TEXT: outside})]
    assert verdicts == [True, False, True, False], verdicts


def test_a_packed_pair_reading_another_documents_view_is_refused_on_the_host_and_device():
    """Packed views (each student document's view the teacher's document of its number, `Pack.along`): a
    student position paired past its own document's view, into the next document's, whose next token there
    happens to be the student's target, is refused by the host's admission and the step's alike; and a pair
    past the view's end is refused alike, where the host's gather raised an IndexError and the device's
    clamped (row 19460: both checked only that the pair's two teacher places share a document)."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT
    from dew.layout import coordinates

    objective, _ = paired_distillation(tiled=False)
    # The student's two documents, the second's first token the first's last; each view a context token
    # before its document's.
    student = np.asarray([[10, 11, 12, 13, 13, 20, 21, 22, 23]], np.int32)
    segments = np.asarray([[1, 1, 1, 1, 2, 2, 2, 2, 2]], np.int32)
    positions = np.asarray([[0, 1, 2, 3, 0, 1, 2, 3, 4]], np.int32)
    batch = {TEXT_KEY: student, "text_coordinates": coordinates(
                 segments=segments, positions=positions, max_segments=9, right_padded=True, xp=np),
             TEACHER_TEXT: np.asarray([[1, 10, 11, 12, 13, 2, 13, 20, 21, 22, 23]], np.int32),
             f"{TEACHER_TEXT}_segment_ids": np.asarray([[1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]], np.int32),
             f"{TEACHER_TEXT}_positions": np.asarray([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]], np.int32),
             TEACHER_POSITIONS: np.asarray([[1, 2, 3, 4, 1, 2, 3, 4, 5]], np.int32)}
    objective.admit(batch)
    verdict = jax.jit(objective.admit_device)
    assert bool(verdict(batch))
    # The third token of the first document paired with the second's view's context, whose next token is the
    # first document's fourth; and the first token paired past the view's end.
    for places in ([[1, 2, 5, 4, 1, 2, 3, 4, 5]], [[30, 2, 3, 4, 1, 2, 3, 4, 5]]):
        crossing = {**batch, TEACHER_POSITIONS: np.asarray(places, np.int32)}
        with pytest.raises(ValueError):
            objective.admit(crossing)
        assert not bool(verdict(crossing)), places


@pytest.mark.mesh(devices=4)
def test_a_teacher_view_split_over_an_explicit_sequence_axis_is_admitted_in_the_step():
    """A step whose `DeviceStep`s pass the host's admission by checks the teacher's view in its own
    (`admit_device`) where an Explicit sequence axis splits the view's tokens: its pairs read along whole
    rows (`gather_positions`), a misaligned pair refused, as on one device (row 19484: the raw gather of a
    sequence-split view failed to trace)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.batch import TEACHER_TEXT

    objective, _ = paired_distillation(tiled=False)
    rng = np.random.default_rng(19484)
    batch = prefixed_batch(rng.integers(1, 64, (4, 9)).astype(np.int32),
                           rng.integers(1, 64, (4, 3)).astype(np.int32))
    wrong = np.asarray(batch[TEACHER_TEXT]).copy()
    wrong[1, 3 + 6] = (wrong[1, 3 + 6] % 63) + 1
    mesh = jax.make_mesh((2, 2), ("fsdp", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])

    def placed(batch):
        return {name: jax.device_put(value, NamedSharding(mesh, P("fsdp", "sequence") if name == TEACHER_TEXT
                                                          else P("fsdp")))
                for name, value in batch.items()}

    with jax.set_mesh(mesh):
        verdicts = [bool(jax.jit(objective.admit_device)(placed(held)))
                    for held in (batch, {**batch, TEACHER_TEXT: jnp.asarray(wrong)})]
    assert verdicts == [True, False], verdicts


@pytest.mark.mesh(devices=4)
def test_packed_views_split_over_an_explicit_sequence_axis_are_admitted_in_the_step():
    """Packed student tokens and teacher views, every row operand split over an Explicit sequence axis (as a
    `DeviceStep` leaves them): the step's admission (`admit_device`) reads each whole along its rows before
    trimming it by a token, admitting the views' pairs and refusing a misaligned one, as on one device
    (row 19498: a trim of a sequence-split operand failed to trace)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT
    from dew.layout import coordinates

    objective, _ = paired_distillation(tiled=False)
    rows = np.ones((2, 1), np.int32)
    student = rows * np.asarray([10, 11, 12, 13, 20, 21, 22, 23, 24, 25], np.int32)
    segments, positions = rows * np.asarray([1] * 4 + [2] * 6), rows * np.asarray([*range(4), *range(6)])
    batch = {TEXT_KEY: student, "text_coordinates": coordinates(
                 segments=segments, positions=positions, max_segments=10, right_padded=True, xp=np),
             TEACHER_TEXT: rows * np.asarray([1, 10, 11, 12, 13, 2, 20, 21, 22, 23, 24, 25], np.int32),
             f"{TEACHER_TEXT}_segment_ids": rows * np.asarray([1] * 5 + [2] * 7, np.int32),
             f"{TEACHER_TEXT}_positions": rows * np.asarray([*range(5), *range(7)], np.int32),
             TEACHER_POSITIONS: rows * np.asarray([1, 2, 3, 4, 1, 2, 3, 4, 5, 6], np.int32)}
    wrong = {**batch, TEACHER_POSITIONS: rows * np.asarray([1, 3, 3, 4, 1, 2, 3, 4, 5, 6], np.int32)}
    mesh = jax.make_mesh((2, 2), ("fsdp", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])

    def placed(leaf):
        split = P("fsdp", "sequence") if np.ndim(leaf) == 2 and np.shape(leaf)[1] % 2 == 0 else P("fsdp")
        return jax.device_put(leaf, NamedSharding(mesh, split))

    with jax.set_mesh(mesh):
        verdicts = [bool(jax.jit(objective.admit_device)(jax.tree.map(placed, held)))
                    for held in (batch, wrong)]
    assert verdicts == [True, False], verdicts


def test_a_teacher_reading_its_prompt_by_its_roles_reads_its_own_views():
    """A teacher that reads its prompt by its tokens' roles (`LMObjective(prefix="prompt")`) over its own view
    of records carrying their roles (`Prefixed`): the view carries its roles, its context's an
    instruction's, the teacher admits it, and the KL the distillation reports is the student's predictions
    against the teacher's over its view and its roles (row 19441: the view carried its tokens alone, which
    the teacher refused)."""
    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT
    from dew.data.chat import Role

    objective, params = paired_distillation(tiled=False, prefix="prompt")
    rng = np.random.default_rng(19441)
    tokens = rng.integers(1, 64, (2, 9)).astype(np.int32)
    roles = np.repeat(np.where(np.arange(9) < 4, Role.USER, Role.ASSISTANT)[None], 2, axis=0).astype(np.int32)
    batch = prefixed_batch(tokens, rng.integers(1, 64, (2, 3)).astype(np.int32), roles)
    viewed = np.asarray(batch[f"{TEACHER_TEXT}_roles"])
    np.testing.assert_array_equal(viewed, np.concatenate([np.full((2, 3), Role.SYSTEM), roles], axis=1))
    objective.admit({name: np.asarray(value) for name, value in batch.items()})
    _, aux = jax.jit(lambda batch: objective.scalar_loss(params, batch, first_step()))(batch)
    kl, _ = paired_kl(objective, params, batch, np.asarray(batch[TEACHER_POSITIONS])[:, :-1])
    assert_rows_near([[float(aux.metrics["distill/kl"])]], [[kl]], "prompt-read kl", scaled=1e-5)


def test_packed_teacher_views_pair_each_document_with_its_own_through_the_data_chain():
    """Documents each with a context only the teacher reads (`Prefixed`'s `context_field`), packed two to a
    window, the teacher's views along an axis of their own (`Pack.along`) and each token's place in its own
    document's view beside the student's tokens: the host admits every window (each paired position predicts
    the student's target), and the KL the distillation reports is each document's own, read alone, summed
    over the windows' targets (its views' documents found at their first slots, `Coordinates.firsts`)."""
    import contextlib

    from dew.batch import TEACHER_POSITIONS, TEACHER_TEXT
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.sources.memory import Memory
    from dew.data.steps.text import Prefixed

    rng = np.random.default_rng(1934)
    docs = [{TEXT_KEY: rng.integers(1, 64, size).astype(np.int32),
             "hint": rng.integers(1, 64, hint).astype(np.int32)}
            for size, hint in ((4, 2), (4, 3), (5, 2), (3, 4))]
    chain = (Memory(docs).map(Prefixed(context_field="hint"))
             .pack(9, fields=(TEXT_KEY, TEACHER_POSITIONS), along=((TEACHER_TEXT, 16),)).repeat(1).batch(2))
    loader = compile(chain, read="streamed", steps=1,
                     loading=Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1))
    with contextlib.closing(loader.train(DataPartition())) as windows:
        batch = next(iter(windows))
    objective, params = paired_distillation(tiled=False)
    objective.admit(batch)
    metrics = jax.jit(lambda trainable: objective.scalar_loss(
        {**params, "params": trainable}, jax.tree.map(jnp.asarray, batch), first_step())[1].metrics)(
            params["params"])

    total = mass = 0.0
    for doc in docs:
        alone = prefixed_batch(doc[TEXT_KEY][None], doc["hint"][None])
        kl, _ = paired_kl(objective, params, alone, np.asarray(alone[TEACHER_POSITIONS])[:, :-1])
        targets = len(doc[TEXT_KEY]) - 1
        total, mass = total + kl * targets, mass + targets
    assert_rows_near([[float(metrics["distill/kl"])]], [[total / mass]], "packed paired kl", scaled=1e-5)


@pytest.mark.mesh(devices=4)
def test_a_paired_teacher_view_distills_alike_on_an_explicit_mesh_splitting_its_sequences():
    """A tiled distillation reading the teacher's own view, its rows split over fsdp and their positions over
    a sequence axis, every axis Explicit: the teacher's states read at the student's paired positions are laid
    as the student's tokens lie (`dew.nn.scatter.gather_positions`), and its loss and gradient are one
    device's."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    objective, params = paired_distillation(tiled=True)
    rng = np.random.default_rng(19341)
    batch = prefixed_batch(rng.integers(1, 64, (4, 9)).astype(np.int32), rng.integers(1, 64, (4, 4)).astype(
        np.int32))

    def learned(params, batch):
        return jax.jit(jax.value_and_grad(lambda trainable: objective.scalar_loss(
            {**params, "params": trainable}, batch, first_step())[0]))(params["params"])

    alone = learned(params, batch)
    mesh = jax.make_mesh((2, 2), ("fsdp", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        placed = learned(jax.device_put(params, NamedSharding(mesh, P())),
                         jax.device_put(batch, NamedSharding(mesh, P("fsdp"))))
    def near(one, other) -> None:
        assert_rows_near(np.reshape(one, (1, -1)), np.reshape(other, (1, -1)), "meshed paired distillation",
                         scaled=2e-5)

    jax.tree.map(near, placed, alone)


def test_a_distillations_teacher_flops_count_its_own_views_tokens():
    """A distillation's FLOPs count its teacher's forward over the teacher's own view where the batch carries
    one (`TEACHER_TEXT`), a context before the student's tokens adding to it, its student's over its own."""
    from dew.batch import TEACHER_TEXT

    objective, _ = paired_distillation(tiled=False)
    rng = np.random.default_rng(19342)
    tokens = rng.integers(1, 64, (2, 9)).astype(np.int32)
    batch = {name: np.asarray(value) for name, value in prefixed_batch(
        tokens, rng.integers(1, 64, (2, 4)).astype(np.int32)).items()}
    student = objective.student.training_flops(None, {TEXT_KEY: tokens})
    teacher = objective.teacher.model_flops(None, {TEXT_KEY: batch[TEACHER_TEXT]})
    counted = student + teacher + 3 * objective._projected_flops(batch)
    assert_rows_near([[objective.training_flops(None, batch)]], [[counted]], "paired flops", scaled=1e-9)
    assert teacher > objective.teacher.model_flops(None, {TEXT_KEY: tokens})


def test_a_read_resumed_under_another_teacher_view_is_refused():
    """A read of rows with the teacher's view (`Prefixed`) saved its position under that view's context; a
    read under another context refuses it (`PlanChanged`), its rows not the rows the saved one would have
    read on."""
    import contextlib

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.plan import PlanChanged
    from dew.data.sources.memory import Memory
    from dew.data.steps.text import Prefixed

    docs = [{TEXT_KEY: np.arange(index, index + 9, dtype=np.int32)} for index in range(1, 9)]

    def read(context: tuple[int, ...]):
        loader = compile(Memory(docs).map(Prefixed(context=context)).repeat(1).batch(2), read="streamed",
                         steps=2, loading=Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1))
        return loader.train(DataPartition())

    with contextlib.closing(read((1, 2))) as first:
        next(iter(first))
        saved = first.get_state()
    with contextlib.closing(read((3,))) as other, pytest.raises(PlanChanged):
        other.set_state(saved)
