"""`Decide`: batching, tournaments, calibration and Jev's wire form, against Laya's own agent."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from decision_support import decision_rows
from model_support import attending

from dew.decision import Calibration, Decide, Example, Question
from dew.decision.layout import SegmentLayout

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
TINY = FIXTURES / "tiny"
CASES = json.loads((FIXTURES / "cases.json").read_text())


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(TINY, param_dtype="float32")


def answered():
    """Every case's questions, each answered with its first option."""
    return [Example.of({"state": request["state"], "questions": request["questions"],
                        "answers": dict.fromkeys(request["questions"], 0)})
            for request in CASES.values()]


def trained_runs(decide, tmp_path, count: int, name: str) -> list[str]:
    """Independent checkpoints at successive step counts for averaging."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.decision import DecisionObjective
    from dew.training.trainer import Trainer

    runs, rows = [], answered()
    for index in range(count):
        objective = DecisionObjective(decide)
        data = decision_rows(rows * 2, 8, rows, objective=objective.data())
        directory = str(tmp_path / f"{name}{index}")
        with Checkpoints(directory, keep=1) as checkpoints:
            Trainer(objective, optax.adam(1e-3), key=index, checkpoints=checkpoints).fit(
                data, steps=index + 1, log_every=100, checkpoint_every=index + 1, eval_every=100)
            checkpoints.wait()
        runs.append(directory)
    return runs


def assert_averaged_release(runs, directory):
    import dataclasses

    from dew.inference.loading import pipeline

    task = Decide.averaged(runs, calibrate_on=answered() * 10)
    assert task.calibration != Calibration()
    task.save(directory)
    requests = [(body["state"], {name: Question.from_wire(wire) for name, wire in body["questions"].items()})
                for body in CASES.values()]
    expected = [task(*request) for request in requests]
    for reloaded in (Decide.from_run(directory), pipeline(directory)):
        assert isinstance(reloaded, Decide)
        assert reloaded.layout == task.layout and reloaded.weights == task.weights
        assert reloaded.calibration == task.calibration
        for leaf, own in zip(jax.tree.leaves(reloaded.variables),
                             jax.tree.leaves(task.variables), strict=True):
            np.testing.assert_array_equal(np.asarray(leaf), np.asarray(own))
        for request, answers in zip(requests, expected, strict=True):
            found = reloaded(*request)
            assert found.keys() == answers.keys()
            for name in answers:
                np.testing.assert_equal(dataclasses.asdict(found[name]), dataclasses.asdict(answers[name]))
    Decide.from_run(directory).save(directory)
    with pytest.raises(ValueError):
        task.save(runs[0])


@attending("xla")
@pytest.mark.mesh(devices=8)
def test_a_native_release_keeps_its_backbones_token_table_in_host_memory(decide, tmp_path):
    """A decision task's native release nests its decoder beside its head, and its weights are placed under
    the decoder's axes there: the token table a layout names at that path stays in host memory, every row as
    the task held it."""
    from dew.inference.loading import pipeline
    from dew.training import Layout, MeshSpec

    decide.native_plan("no head's files hold it").write(tmp_path / "release")
    layout = Layout(min_shard=1, tolerance=1.0, host_parameters=("params/backbone/embed_tokens/embedding",))
    served = pipeline(str(tmp_path / "release"), mesh=MeshSpec(), layout=layout)
    assert isinstance(served, Decide)
    held = jax.tree_util.tree_leaves_with_path(served.variables["params"])
    own = {jax.tree_util.keystr(path): leaf
           for path, leaf in jax.tree_util.tree_leaves_with_path(decide.variables["params"])}
    hosted = {jax.tree_util.keystr(path): leaf for path, leaf in held
              if leaf.sharding.memory_kind == "pinned_host"}
    table = "['backbone']['embed_tokens']['embedding']"
    assert [*hosted] == [table]
    np.testing.assert_array_equal(hosted[table], own[table])


@attending("xla")
def test_an_averaged_task_of_any_layout_saves_reloads_and_serves_as_it_was(decide, tmp_path):
    from dew.checkpoints import NotOneModel
    from dew.inference.tasks import SavedRun
    from dew.nn.kernels import generation

    layout = SegmentLayout.state_first_row(max_len=decide.layout.max_len,
                                          head_max_len=decide.layout.head_max_len)
    markers = trained_runs(decide, tmp_path, 2, "markers")
    first = trained_runs(replace(decide, layout=layout), tmp_path, 2, "first")
    for name, runs in (("markers", markers), ("first", first)):
        assert_averaged_release(runs, str(tmp_path / name))
    with pytest.raises(NotOneModel):
        Decide.averaged([markers[0], first[0]])

    with generation.run_precision(replace(generation.numerics(), forms="accurate")):
        [accurate] = trained_runs(decide, tmp_path, 1, "accurate")
    pair = [markers[0], accurate]
    precisions = tuple(SavedRun.pinned(directory).precision for directory in pair)
    assert precisions[0] != precisions[1]
    task, turned = Decide.averaged(pair), Decide.averaged(pair[::-1])
    assert (task.precision, turned.precision) == precisions
    for leaf, again in zip(jax.tree.leaves(task.variables), jax.tree.leaves(turned.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(again))


def test_code_readout_rows_step_with_adamw_not_muon():
    """`CodeReadout.rows` declares `('output', 'embed')`, so `muon_partition` assigns this discrete
    label lookup table to AdamW (matching `lm_head`) rather than Muon, and an 8-way FSDP mesh shards
    the `[255, 4096]` table along its `embed` axis as `P(None, 'fsdp')`."""
    import jax.numpy as jnp
    from jax.sharding import AbstractMesh, PartitionSpec

    from dew.batch import unboxed
    from dew.decision.head import CodeReadout
    from dew.decision.inputs import DecisionInputs
    from dew.mesh import DEFAULT_RULES, logical_spec
    from dew.nn.sharding import abstract, boxed, boxed_axes
    from dew.optim import muon_partition

    def _dummy_inputs():
        one = jnp.ones((1, 1), jnp.bool_)
        return DecisionInputs(
            tokens=jnp.zeros((1, 2), jnp.int32),
            segments=jnp.ones((1, 2), jnp.int32),
            kinds=jnp.zeros((1, 1), jnp.int32),
            questions=one,
            spans=jnp.broadcast_to(jnp.asarray([[[0, 1]]], jnp.int32), (1, 1, 2)),
            option_spans=jnp.broadcast_to(jnp.asarray([[[[0, 1]]]], jnp.int32), (1, 1, 1, 2)),
            options=jnp.ones((1, 1, 4), jnp.bool_),
            readout=jnp.zeros((1, 1), jnp.int32),
        )

    inputs = _dummy_inputs()
    head = CodeReadout(features=32, label_ids=tuple(range(255)))
    variables = head.init(jax.random.key(0), jnp.zeros((1, 2, 32), jnp.float32), inputs)
    axes = boxed_axes(variables)
    assert axes[("params", "rows")] == ("output", "embed"), axes
    with boxed(axes):
        part = muon_partition(unboxed(variables["params"]))
    assert part["['rows']"].startswith("adamw"), part

    full_head = CodeReadout(features=4096, label_ids=tuple(range(255)))
    full_vars = abstract(
        full_head.init,
        jax.random.key(0),
        jax.ShapeDtypeStruct((1, 2, 4096), jnp.float32),
        inputs,
    )
    full_axes = boxed_axes(full_vars)
    assert full_axes[("params", "rows")] == ("output", "embed"), full_axes
    spec = logical_spec(
        full_axes[("params", "rows")],
        (255, 4096),
        rules=DEFAULT_RULES,
        mesh=AbstractMesh((8,), ("fsdp",)),
    )
    assert spec == PartitionSpec(None, "fsdp"), spec
