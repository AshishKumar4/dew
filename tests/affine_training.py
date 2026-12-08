"""Training helpers for the affine regression of tests/affine_run.py."""

import jax
import optax
from affine_run import Regression, batches

from dew.data.dataset import Loader
from dew.training import Trainer


def fit_one_step() -> None:
    """One step of a plain run over `batches`, the least `Trainer.fit` that readies its process."""
    Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: batches(), None, None, 8), steps=1, log_every=1)

