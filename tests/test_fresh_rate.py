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

from dew.nn.backbones.decoder_stack import Loop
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


@pytest.mark.mesh(devices=8)
def test_a_run_naming_its_groups_resumes_in_them_at_the_rates_it_names_refused_a_changed_partition(tmp_path):
    """A run that names its groups keeps its own, its fresh group claiming the block and the head; resumed
    from a recipe naming none, it trains on in the groups its record names (row 2391). A run resumed naming
    its groups trains in its own: a group's rate it changes is the rate it resumes at, not its record's;
    groups whose names or patterns differ from its record's, which partition the optimizer state it resumes,
    are refused (the train review of row 5246: a resume kept the record's 30x and reported nothing). Its run
    scores no split, whose passes the groups don't read (the next test reads them with a held chain)."""
    from run_kinds import trained

    run = dataclasses.replace(context_run(tmp_path), validation=None)
    claiming = dataclasses.replace(run, optim=dataclasses.replace(run.optim, param_groups=(FRESH, BASE)))
    named, _ = trained(claiming, tmp_path, "named", trainer=SAVING)
    assert groups(tmp_path, "named")[1] == BASE
    assert groups(tmp_path, "named")[0].learning_rate_multiplier == MULTIPLIER
    claimed(labelled(groups(tmp_path, "named"), named.variables["params"]))
    resumed, _ = trained(run, tmp_path, "named", trainer={**SAVING, "steps": 2})
    assert int(resumed.step) == 2 and groups(tmp_path, "named")[0].learning_rate_multiplier == MULTIPLIER
    slower = dataclasses.replace(FRESH, learning_rate_multiplier=MULTIPLIER / 4)
    resumed, _ = trained(dataclasses.replace(run, optim=dataclasses.replace(run.optim, param_groups=(
        slower, BASE))), tmp_path, "named", trainer={**SAVING, "steps": 3})
    assert int(resumed.step) == 3
    assert groups(tmp_path, "named")[0].learning_rate_multiplier == MULTIPLIER / 4
    # The record's own groups named again, as a saved run's config names them, resume as they stand.
    recorded = groups(tmp_path, "named")
    again, _ = trained(dataclasses.replace(run, optim=dataclasses.replace(run.optim, param_groups=recorded)),
                       tmp_path, "named", trainer={**SAVING, "steps": 4})
    assert int(again.step) == 4 and groups(tmp_path, "named") == recorded
    renamed = ParamGroup("rest", ("*",), decay_norms_and_biases=False)
    with pytest.raises(ValueError):
        trained(dataclasses.replace(run, optim=dataclasses.replace(run.optim, param_groups=(FRESH, renamed))),
                tmp_path, "named", trainer={**SAVING, "steps": 5})


@pytest.mark.mesh(devices=8)
def test_a_run_resumes_its_groups_where_its_record_holds_a_chain_only_its_python_holds(tmp_path):
    """A run whose validation chain only its Python holds resumes in the groups its record names, which
    it reads alone, rebuilding nothing of the chain (row 2391's review): its default fresh group, over its
    context block and head, an adapter left out to keep the run small."""
    from run_kinds import trained

    run = dataclasses.replace(context_run(tmp_path), lora=None)
    held = dataclasses.replace(run, validation=run.validation.map(lambda batch: batch))
    trained(held, tmp_path, "held", trainer=SAVING)
    assert int(trained(held, tmp_path, "held", trainer={**SAVING, "steps": 2})[0].step) == 2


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
    15973). Groups of another partition are refused."""
    run = dataclasses.replace(context_run(tmp_path), validation=None)
    from dew.config import RunConfig

    stale = dataclasses.replace(run, trainer=dataclasses.replace(
        run.trainer, checkpoint_dir=str(tmp_path / "runs"), name="named")).prepare()
    original = launched(run, tmp_path, "named", (FRESH, BASE), 1)
    with pytest.raises(ValueError):
        stale.train("named")
    recorded = groups(tmp_path, "named")
    # A newer save between preparation and training cannot move a prepared resume.
    prepared = RunConfig.load(str(tmp_path / "runs" / "named")).prepare()
    assert int(launched(run, tmp_path, "named", (FRESH, BASE), 2).step) == 2
    assert groups(tmp_path, "named") == recorded
    assert int(prepared.train("named").step) == int(original.step) == 1
    renamed = ParamGroup("rest", ("*",), decay_norms_and_biases=False)
    with pytest.raises(ValueError):
        launched(run, tmp_path, "named", (FRESH, renamed), 3)


@pytest.mark.mesh(devices=8)
def test_the_command_that_started_a_run_whose_named_glob_holds_its_loops_drawn_leaves_resumes_it(tmp_path):
    """A decision run whose loop draws its θ beside the loaded backbone (`Pretrained.with_model`) and
    whose named group claims θ by a pattern of its own trains its fresh head in the group its start added
    for what it drew (`OptimConfig.fresh_groups`), θ in its own; launched again as it started, it resumes
    its own step in those groups (row 15973)."""
    run = dataclasses.replace(context_run(tmp_path), validation=None, context=None, lora=None,
                              loop=Loop(2, step_norm=False, layers=(1, 3), implicit=True))
    looping = ParamGroup("fresh", ("*loop_theta",), learning_rate_multiplier=MULTIPLIER,
                         decay_norms_and_biases=False)
    started = launched(run, tmp_path, "looped", (looping, BASE), 1)
    recorded = groups(tmp_path, "looped")
    labels = labelled(recorded, started.variables["params"])
    assert {label for path, label in labels.items() if path[-1] == "loop_theta"} == {"fresh"}
    assert {label for path, label in labels.items() if path[0] == "head"} == {recorded[1].name}
    assert [group.name for group in recorded] == ["fresh", recorded[1].name, "base"]
    assert int(launched(run, tmp_path, "looped", (looping, BASE), 2).step) == 2
    assert groups(tmp_path, "looped") == recorded


@pytest.mark.mesh(devices=8)
def test_a_relaunch_that_drops_an_explicit_group_of_its_start_is_refused(tmp_path):
    """A decision run whose explicit group, at a rate of its own, claims its fresh head by its own pattern
    under the name its start would give a group of what it drew (`OptimConfig.fresh_groups`) resumes as
    launched; relaunched without that group, it is refused, not trained on in a default group at the
    fresh rate in its place."""
    run = dataclasses.replace(context_run(tmp_path), validation=None, context=None, lora=None)
    explicit = ParamGroup("fresh", ("head/*",), learning_rate_multiplier=3.0, decay_norms_and_biases=False)
    launched(run, tmp_path, "explicit", (explicit, BASE), 1)
    assert int(launched(run, tmp_path, "explicit", (explicit, BASE), 2).step) == 2
    with pytest.raises(ValueError):
        launched(run, tmp_path, "explicit", (BASE,), 3)
    # A start whose groups name the backbone and then the head, no catch-all, relaunched in one group that
    # leads with the head: another partition, refused.
    split = (ParamGroup("backbone", ("backbone/*",)), ParamGroup("head", ("head/*",)))
    launched(run, tmp_path, "split", split, 1)
    with pytest.raises(ValueError):
        launched(run, tmp_path, "split", (ParamGroup("all", ("head/*", "backbone/*")),), 2)


def test_a_run_drawing_nothing_fresh_resumes_its_claiming_group_as_its_record_holds_it(tmp_path):
    """A run that draws nothing fresh, naming a group that would claim what it drew beside patterns of its
    own (`ParamGroup.fresh`), resumes in the group its record holds, resolved as its start resolved it,
    the record's optimizer building as it is."""
    from run_kinds import lm

    from dew.config import RunConfig

    run, whole = lm(tmp_path, drawn=False), (ParamGroup("all", ("*",), fresh=True),)
    launched(run, tmp_path, "lm", whole, 1)
    recorded = groups(tmp_path, "lm")
    assert int(launched(run, tmp_path, "lm", whole, 2).step) == 2
    assert groups(tmp_path, "lm") == recorded and not recorded[0].fresh
    RunConfig.load(str(tmp_path / "runs" / "lm")).optim.build(2)

