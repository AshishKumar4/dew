"""A run's surface (API03): its everyday settings named plainly and once, in Python and on its command
line, each choice a subcommand of plain flags."""

import dataclasses

import optax
import pytest
from affine_run import Regression

from dew.optim import AdamW, Cosine, OptimConfig
from dew.training import Trainer


def test_each_choice_of_a_run_is_a_subcommand_of_plain_flags():
    """Every choice a run makes on its command line is a subcommand whose settings are plain flags, no
    record written as JSON (API03): its optimizer's (`optim.optimizer:muon`), a flag of the default's own
    settings choosing the default (`--optim.optimizer.b2` an AdamW's), its schedule's, chosen by a flag
    of its settings alone, its numerics' preset (`trainer.precision:bf16-true`), its checkpoints kept and
    ranked, and each op's kernel; and `--help` renders every one."""
    from dew.config.lm import LMRunConfig
    from dew.kernels import Kernels
    from dew.nn.precision import numerics_of
    from dew.optim import Cosine, Muon
    from dew.training import Best, Keep

    chosen = LMRunConfig.cli(["optim.optimizer:muon", "--optim.optimizer.consistent-rms", "0.2",
                              "--optim.schedule.warmup-steps", "10", "trainer.precision:bf16-true",
                              "--trainer.keep.latest", "3", "--trainer.best.metric", "val/accuracy",
                              "--trainer.best.mode", "max", "--diagnostics.kernels.attention", "xla",
                              "--trainer.steps", "100", "--trainer.accumulation", "2"])
    assert chosen.optim.optimizer == Muon(consistent_rms=0.2), chosen.optim
    assert isinstance(chosen.optim.schedule, Cosine) and chosen.optim.schedule.warmup_steps == 10
    assert chosen.optim.rate == dataclasses.replace(chosen.optim.schedule, peak_value=chosen.optim.lr)
    assert chosen.trainer.precision == numerics_of("bf16-true"), chosen.trainer.precision
    assert (chosen.trainer.keep, chosen.trainer.best) == (Keep(latest=3), Best("val/accuracy", mode="max"))
    assert chosen.diagnostics.kernels == Kernels(attention="xla")
    assert (chosen.trainer.steps, chosen.trainer.accumulation) == (100, 2)
    default = LMRunConfig.cli([]).optim.optimizer
    assert isinstance(default, AdamW), default
    assert LMRunConfig.cli(["--optim.optimizer.b2", "0.95"]).optim.optimizer == dataclasses.replace(default,
                                                                                                    b2=0.95)
    with pytest.raises(SystemExit) as helped:
        LMRunConfig.cli(["--help"])
    assert helped.value.code == 0


@pytest.mark.parametrize("optimizer", [optax.sgd(0.1), OptimConfig(lr=0.1)], ids=["optax", "config"])
@pytest.mark.parametrize("stated", [{"lr": 3e-4}, {"schedule": Cosine(warmup_steps=1)}, {"clip": 1.0}],
                         ids=["lr", "schedule", "clip"])
def test_a_rate_beside_an_optimizer_that_states_its_own_is_refused(optimizer, stated):
    """A trainer's `lr`, `schedule` and `clip` set the run of an optimizer's spec (`Trainer(objective,
    Muon(), lr=3e-4)`); beside an `OptimConfig` or an Optax transformation, each of which states its own, a
    rate is named twice and the trainer is refused as it is made, never one silently written over the
    other."""
    with pytest.raises(ValueError):
        Trainer(Regression(), optimizer, **stated)
