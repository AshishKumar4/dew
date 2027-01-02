"""A group of a run's freshly drawn modules: the modules a run draws beside a loaded base train in a
group of their own, by default at the fresh rate on the run's schedule (`OptimConfig.fresh_groups`), or
in a named group that claims them (`ParamGroup.fresh`), at that group's rate (row 2391)."""

import dataclasses

import jax
import optax
import pytest
from model_support import attending
from optim_support import drawn_tree
from reference_error import assert_as_exact
from torch_layout import node

from dew.nn.cross_attention import CrossAttention, crossing
from dew.optim import FRESH_LEARNING_RATE, Adam, OptimConfig, ParamGroup, param_labels

RATE, MULTIPLIER = 1e-5, 30.0
FRESH = ParamGroup("fresh", fresh=True, learning_rate_multiplier=MULTIPLIER, decay_norms_and_biases=False)
BASE = ParamGroup("base", ("*",), decay_norms_and_biases=False)


def labelled(groups: tuple[ParamGroup, ...], params) -> dict[tuple[str, ...], str]:
    """Each parameter of `params`, by its path, and the group it steps in (`param_labels`)."""
    labels = param_labels(groups)(params)
    return {tuple(getattr(entry, "key", entry) for entry in path): label
            for path, label in jax.tree_util.tree_leaves_with_path(labels)}


@attending("reference")
@pytest.mark.parametrize("named", [(), (FRESH, BASE)], ids=["no groups", "a fresh group"])
def test_a_trainer_given_a_config_steps_its_objectives_fresh_modules_at_their_groups_rate(named):
    """A `Trainer` built directly over a decision whose source drew a cross-attention block beside its
    loaded backbone, given an `OptimConfig`, steps the block at its fresh group's rate and the backbone at
    the config's, as a configured run does (`OptimConfig.claiming`): naming no groups, at the default fresh
    group's `FRESH_LEARNING_RATE`; naming a group that claims the fresh modules, at that group's. The block
    stepped at 1e-5 with the backbone, and a group naming the claim was refused before training (the
    evening spec pass over training.md, its first finding), each on par with Adam stepping the parameter
    alone at its rate (check 1)."""
    from test_decision_context import LLAMA, SPECIALS

    from dew.data.text import ByteTokenizer
    from dew.decision.objective import DecisionObjective
    from dew.interop import Pretrained
    from dew.training import Trainer

    source = Pretrained.load(LLAMA, dtype="float32").with_cross_attention(
        CrossAttention((0,), 8), key=0, frozen=False)
    decision = DecisionObjective(source, tokenizer=ByteTokenizer(), specials=SPECIALS)
    trainer = Trainer(decision, OptimConfig(optimizer=Adam(), lr=RATE, param_groups=named), key=0)
    trainer._horizon(4)
    params = jax.eval_shape(lambda: decision.init(jax.random.key(0)))["params"]
    labels = labelled(OptimConfig(param_groups=(FRESH, BASE)).with_fresh(
        decision.fresh_modules()).param_groups, params)
    fresh = next(path for path, label in labels.items() if label == "fresh" and crossing(path))
    base = next(path for path, label in labels.items() if label == "base")
    multiplier = MULTIPLIER if named else FRESH_LEARNING_RATE / RATE

    def compared(path, rate):
        reference = optax.adam(rate)

        def grouped(values, gradients):
            changed, _ = trainer.optimizer.update(gradients, trainer.optimizer.init(values), values)
            return [node(changed, path)]

        def alone(values, gradients):
            variable = node(values, path)
            return [reference.update(node(gradients, path), reference.init(variable), variable)[0]]

        assert_as_exact(grouped, alone, lambda seed: drawn_tree(params, seed), "/".join(path),
                        seeds=8, truth_fn=alone)

    compared(fresh, RATE * multiplier)
    compared(base, RATE)


def test_a_distillations_student_trains_the_modules_its_source_drew_fresh_in_the_fresh_group():
    """A distillation whose student's source drew a cross-attention block beside its loaded backbone
    draws it fresh as its student does (`DistillationObjective.fresh_modules`, `fresh_trained`), so a
    trainer over it steps the block in the fresh group and none of the teacher's parameters there, where
    the distillation declared none and stepped the block at the base rate (the Pass-1 audit's wrapper
    capability)."""
    from test_decision_context import LLAMA

    from dew.interop import Pretrained
    from dew.objectives import DistillationObjective
    from dew.objectives.distillation import TEACHER
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer

    source = Pretrained.load(LLAMA, dtype="float32").with_cross_attention(
        CrossAttention((0,), 8), key=0, frozen=False)
    student = LMObjective(source, 8, ema_decay=None)
    distilled = DistillationObjective(student, LMObjective(Pretrained.load(LLAMA, dtype="float32"), 8,
                                                           ema_decay=None))
    assert student.fresh_modules() and distilled.fresh_modules() == student.fresh_modules()
    assert distilled.fresh_trained() == student.fresh_trained()
    trainer = Trainer(distilled, OptimConfig(optimizer=Adam(), lr=RATE), key=0)
    trainer._horizon(4)
    params = jax.eval_shape(lambda: distilled.init(jax.random.key(0)))["params"]
    labels = labelled(trainer._config.param_groups, params)
    crossed = {label for path, label in labels.items() if crossing(path) and path[0] != TEACHER}
    assert crossed == {"fresh"}, crossed
    assert not {label for path, label in labels.items() if path[0] == TEACHER} & {"fresh"}


def groups(root, name: str) -> tuple[ParamGroup, ...]:
    """The param groups the run `name` under `root` records."""
    from dew.config import RunConfig

    return RunConfig.load(str(root / "runs" / name)).optim.param_groups


def context_run(root):
    """A decision run whose context layer draws a cross-attention block over its loaded backbone, an
    adapter on its queries."""
    from run_kinds import decision
    from test_decision_recipe import QWEN

    from dew.decision.config import CrossContext
    from dew.lora import LoRA

    return dataclasses.replace(decision(root, drawn=False), pretrained=str(QWEN),
                               context=CrossContext(layers=(0,), length=16),
                               lora=LoRA(rank=2, modules=("q_proj",)))


SAVING = {"checkpoint_every": 1}


def claimed(labels: dict) -> None:
    """The cross-attention block and the head step in the fresh group, the adapter's factors in the
    base group."""
    assert {label for path, label in labels.items() if crossing(path) or path[0] == "head"} == {"fresh"}
    assert {label for path, label in labels.items() if "lora" in "/".join(path).lower()} == {"base"}


def launched(run, root, name: str, named: tuple[ParamGroup, ...], steps: int):
    """`run` naming `named` groups, trained under `name` to `steps` as its command line trains it: a launch
    after the first resumes the step it saved from that step's own declaration (`RunConfig.resumed_own`),
    so its objective draws nothing fresh beside a loaded base."""
    from run_kinds import trained

    grouped = dataclasses.replace(run, optim=dataclasses.replace(run.optim, param_groups=named))
    return trained(grouped, root, name, trainer={**SAVING, "name": name, "steps": steps})[0]


@pytest.mark.mesh(devices=8)
def test_the_command_that_started_a_run_naming_a_fresh_group_resumes_it(tmp_path):
    """A decision run naming a group that claims what it draws fresh (`ParamGroup.fresh`), launched again
    as it started, resumes its own step in the groups its record holds: its resumed objective draws nothing
    fresh, and its groups claim what its start drew as the record holds it (`OptimConfig.resuming`, row
    15973). Resumed naming no groups it trains on in its record's (row 2391); naming its record's own with a
    rate changed, at the rate it names (the train review of row 5246: a resume kept the record's 30x and
    reported nothing). Groups of another partition are refused."""
    run = dataclasses.replace(context_run(tmp_path), validation=None)
    from dew.config import RunConfig

    stale = dataclasses.replace(run, trainer=dataclasses.replace(
        run.trainer, checkpoint_dir=str(tmp_path / "runs"), name="named")).prepare()
    original = launched(run, tmp_path, "named", (FRESH, BASE), 1)
    with pytest.raises(ValueError):
        stale.train("named")
    recorded = groups(tmp_path, "named")
    assert recorded[0].learning_rate_multiplier == MULTIPLIER and recorded[1] == BASE
    claimed(labelled(recorded, original.variables["params"]))
    # A newer save between preparation and training cannot move a prepared resume.
    prepared = RunConfig.load(str(tmp_path / "runs" / "named")).prepare()
    assert int(launched(run, tmp_path, "named", (FRESH, BASE), 2).step) == 2
    assert groups(tmp_path, "named") == recorded
    assert int(prepared.train("named").step) == int(original.step) == 1
    assert int(launched(run, tmp_path, "named", (), 3).step) == 3 and groups(tmp_path, "named") == recorded
    slower = (dataclasses.replace(recorded[0], learning_rate_multiplier=MULTIPLIER / 4), recorded[1])
    assert int(launched(run, tmp_path, "named", slower, 4).step) == 4 and groups(tmp_path, "named") == slower
    renamed = ParamGroup("rest", ("*",), decay_norms_and_biases=False)
    with pytest.raises(ValueError):
        launched(run, tmp_path, "named", (FRESH, renamed), 5)
