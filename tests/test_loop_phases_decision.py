"""A decision run whose implicit loop's pass count grows with its data's phases (row 5480(a)'s
acceptance): the tiny Qwen 3.5, its rows batched by their tokens after a step that drops some, so each
phase reads per share (`dew.data.dataset.StepPhases`), two sources in two phases on the step clock, its
block [1, 3) run once in the first and twice in the second (`DecoderRunConfig.passes`, `Trainer`'s
`phase_passes`)."""

import csv
import dataclasses
import functools
from pathlib import Path

import jax
import numpy as np
import pytest
from run_kinds import MostlyKept, trained

from dew.config import ModelConfig
from dew.data import Files, Loading, Phase, Steps, phases
from dew.decision import decisions
from dew.decision.config import DecisionRunConfig, RowBudgets
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop

QWEN35 = Path(__file__).parent / "fixtures" / "hf" / "qwen35-native-tiny"
"""The tiny Qwen 3.5, with its tokenizer, which lays a decision's rows out."""
MAX_LEN = 256
"""A decision row's tokens: room for the tokenizer's chat template, the instructions, the options and a
ticket (at 64 every row was refused as too long, and the read went on without one)."""
TOKENS = 8 * MAX_LEN
"""A batch's token budget: eight rows, which the run's eight row shards divide."""
STEPS = (1, 2)
"""The block's passes a phase."""
PHASE = 2
"""The step the first phase ends at."""
TEAMS = ("billing", "technical", "sales")
"""The team a ticket asks for, its question's options, which a table read by index states."""


def tickets(root: Path, name: str, team: str) -> Files:
    """A source of 32 tickets, each its own text, labelled by its team: its rows are this source's."""
    table = root / f"{name}.csv"
    asked = [(f"{name} charged twice for March", "billing"), (f"{name} the site is down", "technical"),
             (f"{name} how much is the pro plan", "sales"), (f"{name} refund my invoice", team)]
    with table.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "label"])
        writer.writerows((f"{text}, ticket {index}", label) for index in range(8) for text, label in asked)
    return Files(str(table), format="csv")


def asked(rows: Files):
    """`rows` as decision rows, some drawn out, read on past their end, batched by their tokens: a read
    per share."""
    return (rows.pipe(decisions, question="team", options=TEAMS).read("indexed")
            .random_filter_map(MostlyKept()).repeat()
            .batch(tokens=TOKENS).loading(Loading(workers=0)))


LOOP = Loop(STEPS[-1], step_norm=False, layers=(1, 3), implicit=True)
"""The run's implicit loop over the block [1, 3), at the last phase's count."""


def run(root: Path, steps, data, loop: Loop = LOOP) -> DecisionRunConfig:
    del root
    return DecisionRunConfig(pretrained=str(QWEN35),
                             model=ModelConfig(
                                 functools.partial(CausalTransformer, dtype="float32")),
                             rows=RowBudgets(max_len=MAX_LEN),
                             data=data, validation=None, loop=loop, passes=steps)


def phased(root: Path):
    return phases(Phase(asked(tickets(root, "first", "billing")), Steps(PHASE)),
                  Phase(asked(tickets(root, "second", "sales"))))


def named_leaves(variables) -> dict:
    """Each leaf of `variables`' parameters by its path."""
    return {jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_leaves_with_path(variables["params"])}


def parameters(state) -> dict:
    return named_leaves(state.variables)


def theta(state) -> np.ndarray:
    (found,) = [leaf for name, leaf in parameters(state).items() if "loop_theta" in name]
    return found


@pytest.fixture(scope="module")
def ahead(tmp_path_factory):
    """The phases' sources, a serialized topology of eight compile-only H100s (as many as the run's row
    shards, so each reads its phases' rows as the run reads them), and what a run's later phases compiled
    ahead through its record left untuned (`AheadTarget.phases`, `later_phases`, by the trainer's own key of
    each phase's batch): trained by `dew train` with its target the phases after the first, ending with status
    0 and training nothing. Into the run's persistent cache, which a device's run reads as tuned, a step
    compiles only with every choice the GPU kind's runs tuned (`compiling.for_devices`): a host none ran on
    prepares none, its run compiling them on the device (row 6046), each said by its program
    (`CompiledAhead.untuned`)."""
    from jax.experimental import topologies

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training.ahead import CompiledAhead
    from dew.training.targets import AheadTarget

    root = tmp_path_factory.mktemp("phases")
    topology = root / "topology.bin"
    host = compile_only_gpus("sm90", 8, 40 * 2**30)
    topology.write_bytes(topologies.TopologyDescription(list(host)).serialize())
    data = phased(root)
    target = AheadTarget("sm90", 8, topology=str(topology), phases=(1,))
    with pytest.raises(CompiledAhead) as cached:
        trained(run(root, STEPS, data), root, "ahead", lowering=target, trainer={"steps": 4})
    assert cached.value.code == 0 and cached.value.path is None and cached.value.ahead is None
    assert not (root / "runs" / "ahead").exists()
    return root, topology, data, target, cached.value.untuned


def test_a_phased_decision_runs_first_step_and_later_phase_prepare_ahead_alike_untuned(ahead, tmp_path):
    """Its later phase's step compiled ahead (`ahead`) is one program, the one a run naming no phase prepares
    beside its first step, into the cache alike, neither preparable on a host no H100's run left its tuned
    choices beside. The topology states its GPUs' memory: a capacity beside it, which nothing would read, is
    refused."""
    from dew.training.ahead import CompiledAhead
    from dew.training.targets import AheadTarget

    root, topology, data, phases_target, untuned = ahead
    with pytest.raises(ValueError):
        dataclasses.replace(phases_target, capacity_gib=30.0).compile_only()
    with pytest.raises(CompiledAhead) as cached:
        trained(run(root, STEPS, data), tmp_path, "prepared",
                lowering=AheadTarget("sm90", 8, topology=str(topology)), trainer={"steps": 4})
    assert cached.value.code == 0 and cached.value.path is None and cached.value.ahead is None
    assert not (tmp_path / "runs" / "prepared").exists()
    # The phase's step, and the first step beside it.
    assert len(untuned) == 1 and len(set(cached.value.untuned)) == 2
    assert untuned[0] in cached.value.untuned


def test_a_phased_decision_run_resumes_with_its_loops_passes_recomputed_and_refuses_its_untuned_step(
        ahead, tmp_path):
    """Into a file over the host's own topology, which a run takes, the step a run stopped inside its second
    phase would resume with is refused alike, not preparable until such a run has tuned it
    (`compiling.Untuned`): the program its later phase compiled ahead for (`ahead`).

    The run then resumes with its loop's passes recomputed in the backward (`Loop.remat`), memory alone, and
    its θ stated to start elsewhere (`Loop.theta_init`), which the checkpoint's θ replaces (row 15398): the
    resume takes it and trains on through the phase from the checkpoint's θ, where a change of what the run
    computes (its phases' passes) it refuses (row 5558). One stopped run serves both: its resume's lowering is
    refused before it trains."""
    from dew.nn.kernels.options import program_digest
    from dew.nn.kernels.templates import compiling
    from dew.training.targets import AheadTarget

    _, topology, data, _, untuned = ahead
    trained(run(tmp_path, STEPS, data), tmp_path, "stopped", trainer={"steps": 3, "checkpoint_final": True})
    resumed_target = AheadTarget("sm90", 8, path=str(tmp_path / "resumed.ahead"), topology=str(topology))
    with pytest.raises(ValueError) as resumed:
        trained(run(tmp_path, STEPS, data), tmp_path, "stopped", lowering=resumed_target,
                trainer={"steps": 4})
    refused = resumed.value.__cause__
    assert isinstance(refused, compiling.Untuned)
    assert untuned == (program_digest(refused.lowered),)

    recomputed = run(tmp_path, STEPS, data, dataclasses.replace(LOOP, remat=True, theta_init=0.5))
    again, _ = trained(recomputed, tmp_path, "stopped", trainer={"steps": 4, "checkpoint_final": True})
    assert int(again.step) == 4
    assert not np.any(theta(again) == 0.5)
    with pytest.raises(ValueError):
        trained(run(tmp_path, (1, 3), data), tmp_path, "stopped", trainer={"steps": 5,
                                                                           "checkpoint_every": 1})
