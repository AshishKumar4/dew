"""A delayed-scaling NVFP4 run's amax histories as its training steps move them (row 12721): each projection
the recipe takes reads its history and records its rows' largest magnitude a call; the trainer takes the
largest across a step's calls and microbatches and rolls it into the history once per committed update."""

import numpy as np
from arm_forms import switched_off
from delayed_nvfp4 import DELAYED, TEXT, data, delayed_lm, histories

from dew.checkpoints import Checkpoints
from dew.nn.kernels import generation
from dew.nn.kernels.options import compiled_with
from dew.training.distributed import microbatch


def test_a_split_step_rolls_the_largest_its_microbatches_recorded_into_each_history_once_an_update():
    """A step read in two microbatches rolls into each history the largest magnitude its microbatches recorded
    (the window's largest is the largest of its microbatches', so the history does not depend on the split),
    newest first, once an update: after one step each history holds that value and zeros, the larger of the
    steps read whole over each microbatch's rows as the split step reads them (`microbatch`: every second
    row), each a row a data shard as each microbatch is (from JAX 0.12.1 XLA:CPU's dot blocks a step of two
    rows a shard otherwise, its largest an ulp apart, train 1533), every step compiled without XLA:CPU's
    fusions (`arm_forms.switched_off`), its choices and not Dew's; and after the next, the first step's value
    moved one place on, behind the second's."""
    with generation.run_precision(DELAYED), compiled_with(switched_off()):
        halves = delayed_lm(split=2)
        started = histories(halves.place()[0])
        # The split step's first batch, its first sixteen rows, cut as its step cuts it.
        parts = [np.asarray(microbatch({"text": TEXT[:16]}, part, 2)["text"]) for part in range(2)]
        apart = [histories(delayed_lm(split=1).fit(data(8, rows), steps=1)) for rows in parts]
        first = halves.fit(data(), steps=1)
        # Read before the next fit takes the split run's state over (`Trainer.fit`'s `state`).
        recorded = histories(first)
        # The split run's next step, from where its first left its histories.
        second = halves.fit(data(), state=first, steps=2)
    assert started and all(not history.any() for history in started), started
    for one, *halved in zip(recorded, *apart, strict=True):
        np.testing.assert_array_equal(one, np.maximum(*halved))
        assert one[0] > 0 and not one[1:].any(), one
    for after, before in zip(histories(second), recorded, strict=True):
        np.testing.assert_array_equal(after[1], before[0])
        assert after[0] > 0 and not after[2:].any(), after


def test_a_resumed_run_restores_its_amax_histories(tmp_path):
    """A delayed-scaling NVFP4 run's histories are state its checkpoint keeps: a run resumed from it reads
    them as the run that saved them held them, and its next step rolls them on."""
    with generation.run_precision(DELAYED):
        saved = delayed_lm(1, Checkpoints(str(tmp_path))).fit(data(), steps=2, checkpoint_every=1)
        fresh = delayed_lm(1, Checkpoints(str(tmp_path)))
        restored = fresh.place()[0]
        resumed = fresh.fit(data(), steps=3, checkpoint_every=1)
    for one, other in zip(histories(saved), histories(restored), strict=True):
        np.testing.assert_array_equal(one, other)
    for after, before in zip(histories(resumed), histories(saved), strict=True):
        np.testing.assert_array_equal(after[1:3], before[:2])
        assert after[0] > 0, after
