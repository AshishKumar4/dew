"""A corpus's `data/rows` counts its source examples where an objective makes several rows of each, whatever
rows its step makes of them or windows its pack lays them in, counted in the reading process as each
delivered row says (`CorpusCounts.examples`): read by workers, after every batch, and across a saved position
(row 1890)."""

import numpy as np

from dew.batch import VALID_ROWS


def counted(loader, prefix: str = "data/rows/") -> list[float]:
    """The values of `loader`'s metrics under `prefix`."""
    return [value for key, value in loader.statistics().items() if key.startswith(prefix)]


def completed(batch) -> int:
    """The examples a batch completes: its real rows that are their example's last."""
    real = np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool)), bool)
    last = np.asarray(batch["question"]) == np.asarray(batch["id"]) % 3
    return int(np.sum(real & last))
