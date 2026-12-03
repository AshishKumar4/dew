"""A run bounded in steps whose cadence reads its passes (`epoch`, or the default `passes`) counts them
(`dew.data.compile`'s `count_passes`): over a decision table, which a memory read makes rows of with no
record count, it evaluates and checkpoints where a run of its epochs does, resumes counting where it
stopped, and a run whose cadences read no pass compiles as it did."""

import itertools
from pathlib import Path

from run_kinds import decision, scalars, trained

from dew.data.dataset import DataPartition


def evaluated(root: Path, name: str) -> list[int]:
    """The steps the run `name` under `root` logged a validation at."""
    return sorted(step for step, values in scalars(root / "runs" / name).items()
                  if any(key.startswith("val/") for key in values))


def test_a_resumed_run_counts_its_passes_on_from_where_it_stopped(tmp_path):
    """A counting run stopped inside its second pass, or at its first pass's end, and run on to its eight
    steps evaluates where the run nobody stopped does: its count rides in its checkpoint
    (`CONSUMED_EXAMPLES`) and resumes with it."""
    run = decision(tmp_path, drawn=False)
    trained(run, tmp_path, "whole", trainer={"steps": 8, "eval_every": "epoch"})
    whole = evaluated(tmp_path, "whole")
    for stopped in (whole[0], whole[0] + 1):
        name = f"stopped-{stopped}"
        for steps in (stopped, 8):
            trained(run, tmp_path, name, trainer={"steps": steps, "eval_every": "epoch",
                                                  "checkpoint_final": True})
        assert evaluated(tmp_path, name) == sorted({*whole, stopped})


def _loader(chain, *, counting: bool, workers: int = 0, expands: bool = True):
    """`chain` compiled for a run of eight steps, counting its passes or not, its objective making rows of
    each record where it `expands` (`Questioned`)."""
    from data_support import Questioned

    from dew.data.compile import fitted
    from dew.data.dataset import Loading
    from dew.data.pipeline import ObjectiveData

    objective = ObjectiveData(train=(Questioned(),)) if expands else ObjectiveData()
    loader, _ = fitted(chain.loading(Loading(workers=workers)), None, objective=objective, steps=8,
                       count_passes=counting)
    return loader


def _ids(stream, batches: int) -> list[list[int]]:

    import numpy as np

    return [np.asarray(batch["id"]).tolist() for batch in itertools.islice(stream, batches)]


def test_a_take_of_the_chains_own_where_the_count_marks_reads_each_share_as_counting_none():
    """A take of the chain's own before a step rejecting some records (`Keeps`), where a run counting its
    passes marks them, read by two shares: each share reads the records it reads counting none, the take
    no bound of the run's (`MarkCounted`, `examples_limit`), where the take with the mark after it read as
    the run's bound was dealt to the shares as quotas of their own (the theme's re-review, F1)."""
    import numpy as np
    from data_support import Keeps

    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    ids = np.arange(1, 11, dtype=np.int32)
    chain = Pipeline(Memory({"id": ids}, shard_rows=3)).take(5).filter_map(Keeps(3)).read("indexed").batch(2)
    plain, counting = (_loader(chain, counting=asked, expands=False) for asked in (False, True))
    assert counting.pass_examples == 5
    for share in range(2):
        streams = [loader.train(DataPartition(share, 2)) for loader in (plain, counting)]
        try:
            assert _ids(streams[1], 6) == _ids(streams[0], 6)
        finally:
            for stream in streams:
                stream.close()
