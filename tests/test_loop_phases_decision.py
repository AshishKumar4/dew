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


def test_a_phased_decision_run_resumes_with_its_loops_passes_recomputed(tmp_path):
    """A run stopped inside its second phase resumes with its loop's passes recomputed in the backward
    (`Loop.remat`), memory alone, and its θ stated to start elsewhere (`Loop.theta_init`), which the
    checkpoint's θ replaces (row 15398): the resume takes it and trains on through the phase from the
    checkpoint's θ, where a change of what the run computes (its phases' passes) it refuses (row 5558)."""
    data = phased(tmp_path)
    trained(run(tmp_path, STEPS, data), tmp_path, "stopped", trainer={"steps": 3,
                                                                      "checkpoint_every": 1})
    recomputed = run(tmp_path, STEPS, data, dataclasses.replace(LOOP, remat=True, theta_init=0.5))
    resumed, _ = trained(recomputed, tmp_path, "stopped", trainer={"steps": 4,
                                                                   "checkpoint_every": 1})
    assert int(resumed.step) == 4
    assert not np.any(theta(resumed) == 0.5)
    with pytest.raises(ValueError):
        trained(run(tmp_path, (1, 3), data), tmp_path, "stopped", trainer={"steps": 5,
                                                                           "checkpoint_every": 1})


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


def recorded(record, name: str):
    """The value a run's record (`run.json`'s JSON) holds for its field `name`, wherever it states it."""
    if isinstance(record, dict):
        if name in record:
            return record[name]
        found = [recorded(value, name) for value in record.values()]
    elif isinstance(record, list):
        if len(record) == 2 and record[0] == name:
            return record[1]
        found = [recorded(value, name) for value in record]
    else:
        return None
    return next((value for value in found if value is not None), None)


def test_a_phased_runs_later_phase_compiles_ahead_as_the_run_lowers_it_at_its_boundary(tmp_path):
    """A run's later phases compile ahead through its record, trained by `dew train` with its target the
    phases after the first (`AheadTarget.phases`, `later_phases`, by the trainer's own key of each phase's
    batch), over its host's GPUs (here a serialized topology of eight compile-only H100s, as many as the run's
    row shards, so each reads its phases' rows as the run reads them), ending with status 0 and training
    nothing. Into the run's persistent cache, which a device's run reads as tuned, a step compiles only with
    every choice the GPU kind's runs tuned (`compiling.for_devices`): a host none ran on prepares none, its
    run compiling them on the device (row 6046), each said by its program (`CompiledAhead.untuned`). Into a
    file over the host's own topology, which a run takes, the step its resume would take is refused alike, not
    preparable until such a run has tuned it (`compiling.Untuned`): the program the prepare compiled for its
    phase."""
    from jax.experimental import topologies

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import program_digest
    from dew.nn.kernels.templates import compiling
    from dew.training.ahead import CompiledAhead
    from dew.training.targets import AheadTarget

    topology = tmp_path / "topology.bin"
    host = compile_only_gpus("sm90", 8, 40 * 2**30)
    topology.write_bytes(topologies.TopologyDescription(list(host)).serialize())
    data = phased(tmp_path)
    phases_target = AheadTarget("sm90", 8, topology=str(topology), phases=(1,))
    # The topology states its GPUs' memory: a capacity beside it, which nothing would read, is refused.
    with pytest.raises(ValueError):
        dataclasses.replace(phases_target, capacity_gib=30.0).compile_only()
    # Into the cache, the phases named and, with no path, the first step and each later phase's: none
    # preparable on a host no H100's run left its tuned choices beside.
    prepared_target = AheadTarget("sm90", 8, topology=str(topology))
    untuned = {}
    for name, target in (("ahead", phases_target), ("prepared", prepared_target)):
        with pytest.raises(CompiledAhead) as cached:
            trained(run(tmp_path, STEPS, data), tmp_path, name, lowering=target,
                    trainer={"steps": 4})
        assert cached.value.code == 0 and cached.value.path is None and cached.value.ahead is None
        assert not (tmp_path / "runs" / name).exists()
        untuned[name] = cached.value.untuned
    # The phase's step, and the first step beside it.
    assert len(untuned["ahead"]) == 1 and len(set(untuned["prepared"])) == 2
    trained(run(tmp_path, STEPS, data), tmp_path, "stopped", trainer={"steps": 3,
                                                                      "checkpoint_every": 1})
    resumed_target = AheadTarget("sm90", 8, path=str(tmp_path / "resumed.ahead"), topology=str(topology))
    with pytest.raises(ValueError) as resumed:
        trained(run(tmp_path, STEPS, data), tmp_path, "stopped", lowering=resumed_target,
                trainer={"steps": 4})
    refused = resumed.value.__cause__
    assert isinstance(refused, compiling.Untuned)
    assert untuned["ahead"] == (program_digest(refused.lowered),)
    assert untuned["ahead"][0] in untuned["prepared"]
