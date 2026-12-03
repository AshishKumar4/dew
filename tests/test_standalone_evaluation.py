"""Standalone evaluation uses the same variables, RNG and metrics as fit."""


import jax
import numpy as np
import optax
from model_support import attending

from dew import Trainer
from dew.artifacts import TextSamples
from dew.data.dataset import Loader
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective, Perplexity, Samples
from dew.sampling import Sampling
from dew.telemetry.compiles import Compiles


def tiny_decoder(**fields):
    """An eight-token decoder small enough to evaluate in a test, with `fields` changed."""
    return CausalTransformer(**{"vocab_size": 8, "emb_features": 16, "num_layers": 1, "num_heads": 2,
                                "mlp_features": 32, "max_seq_len": 16, "dtype": "float32",
                                **fields})


class Recording:
    def __init__(self):
        self.scalars = []
        self.artifacts = []

    def log(self, scalars, step):
        self.scalars.append(dict(scalars))

    def artifact(self, artifact, step):
        self.artifacts.append(artifact)


@attending("xla")
def test_a_run_compiles_its_evaluations_before_its_first_step():
    """A run that evaluates between steps warms each suite beside its step's compile, before its
    first step, reporting nothing of it: two batches, the loss's reduction and the preview. The
    evaluations it schedules then compile no program between the log of the steps before them
    and their own report, and the tracker holds those evaluations alone."""
    model = tiny_decoder()
    objective = LMObjective(model, seq_len=4, samples=Samples([1, 2], 2, sampling=Sampling(temperature=0)))
    batch = {"text": np.tile(np.array([1, 2, 3, 4, 1], np.int32), (8, 1))}
    data = Loader(lambda partition: iter([batch] * 4), lambda partition: iter([batch, batch]), records=8,
                  batch=8)
    compiled = Compiles(None)

    class Reports(Recording):
        """Each report's step, whether it is an evaluation's, and the programs compiled before it."""
        def __init__(self):
            super().__init__()
            self.reports = []

        def log(self, scalars, step):
            super().log(scalars, step)
            self.reports.append((step, any(name.startswith("val/") for name in scalars), compiled.count))

    tracker = Reports()
    with compiled:
        Trainer(objective, optax.adam(.01), key=jax.random.key(1), tracker=tracker).fit(
            data, steps=4, eval_every=2, log_every=2, metrics=(Perplexity(),), preview=True)
    evaluated = [index for index, (_, evaluation, _) in enumerate(tracker.reports) if evaluation]
    assert [tracker.reports[index][0] for index in evaluated] == [2, 4], tracker.reports
    for index in evaluated:
        (_, steps, before), (_, _, after) = tracker.reports[index - 1], tracker.reports[index]
        assert not steps and before == after, (tracker.reports, compiled.programs)
    assert sum(isinstance(artifact, TextSamples) for artifact in tracker.artifacts) == 2
