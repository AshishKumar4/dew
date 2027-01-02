"""What automatic loading sizes its workers for (`dew.data.dataset.Host`): this process's share of its host
among its pool's processes (`dew._pool.share_host`), and a worker's own memory as a worker of this process
holds it (`dew.data.workers.worker_start`)."""

import contextlib
import dataclasses
import os
import subprocess
import sys
import time

import psutil
import pytest

from dew.data import workers
from dew.data.dataset import Host

QUICKSTART = """
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew import Trainer
from dew.data import Memory
from dew.objectives.base import Aux, Objective

open("ran", "a").write("ran\\n")
x = np.linspace(-1, 1, 32, dtype=np.float32).reshape(32, 1)
data = Memory({"x": x, "y": 2 * x + 1}).shuffle(seed=0).repeat().batch(32)


class Regression(Objective):
    def __init__(self, model):
        self.model = model

    def init(self, key, variables=None):
        return self.model.init(key, jnp.zeros((1, 1), jnp.float32))

    def loss(self, variables, batch, step):
        return self.row_mean((self.model.apply(variables, batch["x"]) - batch["y"]) ** 2, batch), Aux({})


Trainer(Regression(nn.Dense(1)), optax.sgd(0.1), key=jax.random.key(0)).fit(data, steps=20, log_every=10)
open("loaded", "w").write("\\n".join(sys.modules))
"""
"""A training script of no main guard over 32 points in memory, as a quickstart's is, noting each run of its
top level in `ran` and the modules its fit left loaded in `loaded`."""


def test_a_script_of_no_main_guard_training_over_memory_runs_its_top_level_once(tmp_path):
    """`QUICKSTART` run as a script runs its top level once: automatic loading reads its few cheap batches in
    its process, timing no worker's whole start by running the script again (it trained twice, its second
    run inside that measure). Its fit, which launches no kernel and tunes none, loads neither a launch's base
    nor the opt-in tuner."""
    from process_support import fresh_environment

    (tmp_path / "train.py").write_text(QUICKSTART)
    # This checkout's package for the script and the workers it may start, whatever the host installed (row
    # 19854).
    subprocess.run([sys.executable, "train.py"], cwd=tmp_path, env=fresh_environment(), check=True,
                   capture_output=True)
    assert (tmp_path / "ran").read_text() == "ran\n"
    loaded = (tmp_path / "loaded").read_text().split()
    assert "dew.training.trainer" in loaded
    assert not {"dew.nn.kernels.tuning", "dew.nn.kernels.tuning_run"} & {*loaded}


def noted(row, readers):
    """`row` as arrays, its reading process named in the file `readers`."""
    import numpy as np

    with open(readers, "a") as names:
        names.write(f"{os.getpid()}\n")
    return {name: np.asarray(value) for name, value in row.items()}


def _arrays():
    import numpy as np

    return [{"x": np.full(2**20, index, np.uint8)} for index in range(64)]


def _token_ids():
    return [{"x": [index, *range(1000, 1000 + 2**14)]} for index in range(64)]


@pytest.mark.parametrize(("corpus", "branch", "mebibytes", "worked"), [
    (_arrays, "training", 32, False), (_arrays, "training", 1024, True),
    (_token_ids, "training", 20, False), (_token_ids, "training", 1024, True),
    (_arrays, "validation", 32, False), (_arrays, "validation", 1024, True)])
def test_a_corpus_in_memory_starts_a_loading_worker_only_where_one_has_room_for_it(
        tmp_path, corpus, branch, mebibytes, worked):
    """A read of a corpus held in memory, a run's own or its validation's, whose workers are each sent the
    corpus and hold it again: where the memory left beside what a worker imports does not hold the corpus as a
    worker unpickles it (64 MiB of arrays; 40 MiB of token ids, sent in 3), no worker reads a record, its
    first measured among them, and each pass reads in the process; where it holds many, workers do, a
    validation's measured at its first pass alone (row 19943: the first worker, admitted by its imports and
    then by the bytes it was sent, took a host out of memory as it unpickled the corpus)."""
    import functools
    import itertools

    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition

    # Half a host's memory is its workers' budget (`Loading.resolved`).
    host = Host(2, 2 * (workers.worker_start()[1] + mebibytes * 2**20), worker_start=1e-6)
    readers = tmp_path / "readers"
    # Past the shuffle, so each record's reader runs it, where the compile holds what a step before it made.
    chain = Memory(corpus()).shuffle(0).map(functools.partial(noted, readers=str(readers)))
    data = compile(chain.repeat().batch(4), validation=chain.batch(4), read="memory", steps=16,
                   loading=Loading(workers="auto", read_buffer=1, worker_buffer=1, host=host))
    opened, started = data.train if branch == "training" else data.val, []
    assert opened is not None
    for _ in range(2):
        readers.write_text("")
        with contextlib.closing(opened(DataPartition())) as batches:
            read = [int(row) for batch in itertools.islice(batches, 16) for row in batch["x"][:, 0]]
        assert sorted(read) == list(range(64))
        started.append({*readers.read_text().split()} - {str(os.getpid())})
    assert [bool(each) for each in started] == [worked] * 2
    if worked and branch == "validation":
        assert len(started[1]) < len(started[0]), started


def slowed(row):
    """`row` after 6 ms of Python, which a read's workers take off its step."""
    time.sleep(0.006)
    return row


def test_a_fit_reopens_its_automatic_read_in_the_workers_that_keep_up_with_its_timed_step():
    """An automatic read that falls behind reopens at the consumed position. Only a full queue and
    a step covering even the slowest sampled batch can spare the extra worker. A read with no content
    identity cannot reopen exactly and starts all four workers immediately."""
    import math

    import grain.python as pygrain
    import jax
    import optax
    from recording import RecordingTracker
    from test_data_mixtures import READ, Indexed, Regression, assert_same, parameters

    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.pipeline import Pipeline
    from dew.data.sources.grain import from_grain
    from dew.telemetry.records import ReadTimed
    from dew.training import Layout, Observe, Trainer
    from dew.training.reading import TIMED_STEPS, _changes

    def chained(source):
        return Pipeline(source).shuffle(1).map(slowed).repeat(4).batch(8)

    chain = chained(Memory(Indexed(1, 512)))
    host = Host(4, 8 * 2**30, worker_start=1e-6, worker_bytes=1)
    automatic = compile(chain, read="memory", loading=Loading(workers="auto", host=host), steps=20)
    assert automatic.reading is not None and automatic.reading.loading.worker_count == 4
    sample = automatic.reading.loading.sized
    assert sample is not None
    assert not _changes(automatic, sample.slowest, TIMED_STEPS)
    assert _changes(automatic, sample.slowest, TIMED_STEPS - 1) == [(2, sample.python)]
    phased = dataclasses.replace(automatic, phases=(automatic, automatic))
    assert _changes(phased, sample.slowest, TIMED_STEPS) == [(2, sample.python)] * 2
    assert _changes(automatic, sample.python / 2, TIMED_STEPS) == [(3, sample.python)]

    def fitted(loader, tracker=None, observe=None):
        trainer = Trainer(Regression(), optax.sgd(0.5), key=jax.random.key(0), tracker=tracker,
                          layout=Layout(min_shard=1, tolerance=1.0))
        return parameters(trainer.fit(loader, steps=20, log_every=1, observe=observe))

    def processes():
        # This process's children at each step: its read's workers beside any it holds throughout.
        return Observe(1, lambda state: len(psutil.Process().children(recursive=True)))

    tracker, opened = RecordingTracker(), processes()
    timed = fitted(automatic, tracker, opened)
    [reopened] = [value for _, value in tracker.artifacts if isinstance(value, ReadTimed)]
    assert reopened.python_seconds > 0.048, reopened
    assert reopened.workers == min(4, math.ceil(reopened.python_seconds / reopened.step_seconds) + 1)
    held = dict(opened.values)
    assert held[20] - held[6] == reopened.workers - 1, held
    assert_same(timed, fitted(compile(chain, read="memory", loading=READ)), "the reopened read")

    unnamed = compile(chained(from_grain(pygrain.MapDataset.source(Indexed(1, 512)))),
                      loading=Loading(workers="auto", host=host), steps=20)
    assert unnamed.reading is not None and unnamed.reading.loading.worker_count == 4
    relaxed, kept = RecordingTracker(), processes()
    fitted(unnamed, relaxed, kept)
    assert not [value for _, value in relaxed.artifacts if isinstance(value, ReadTimed)]
    assert dict(kept.values)[1] - held[1] == 3, (dict(kept.values), held)
