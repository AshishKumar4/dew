"""A corpus's `data/rows` counts its source examples where an objective makes several rows of each, whatever
rows its step makes of them or windows its pack lays them in, counted in the reading process as each
delivered row says (`CorpusCounts.examples`): read by workers, after every batch, and across a saved position
(row 1890)."""

import numpy as np

from dew.batch import VALID_ROWS
from dew.data.pipeline import Rejected


def counted(loader, prefix: str = "data/rows/") -> list[float]:
    """The values of `loader`'s metrics under `prefix`."""
    return [value for key, value in loader.statistics().items() if key.startswith(prefix)]


class Refusing:
    """An objective's expansion of each record into `id % 3 + 1` rows, refusing every record whose id is a
    multiple of five whole, as a decision layout refuses an example whose row it cannot lay out."""

    identity = "refusing@1"

    def flat_map(self, element):
        if int(element["id"]) % 5 == 0:
            return (Rejected("unfit"),)
        return tuple({"id": element["id"], "question": np.int32(question)}
                     for question in range(int(element["id"]) % 3 + 1))


def completed(batch) -> int:
    """The examples a batch of `Refusing`'s rows completes: its real rows that are their example's last."""
    real = np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool)), bool)
    last = np.asarray(batch["question"]) == np.asarray(batch["id"]) % 3
    return int(np.sum(real & last))


