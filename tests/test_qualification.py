"""Check 1's qualification run (tests/check1_wire.py `QUALIFY`): a site sizes itself and is held to the
count it declares."""

import json

import jax.numpy as jnp
import numpy as np
import pytest
from check1_wire import QUALIFY
from reference_error import StaleSeeds, as_given, assert_as_exact, seeds_for
from truths_ahead import compiled_truths

LABEL = "a reversed dot"


def site():
    """A site's arms, truth and draw: the float32 dot of two vectors of 64, the same dot of the vectors
    reversed, which rounds apart from it and as far from float64, and NumPy's float64 dot."""
    def draw(seed):
        rng = np.random.default_rng([0x51, seed])
        return rng.standard_normal(64).astype(np.float32), rng.standard_normal(64).astype(np.float32)

    reversed_dot = as_given(lambda x, w: np.asarray(jnp.dot(x[::-1], w[::-1])))
    truth = as_given(lambda x, w: np.dot(x.astype(np.float64), w.astype(np.float64)))
    return jnp.dot, reversed_dot, truth, draw


pytestmark = pytest.mark.usefixtures("unqualified")


def test_a_site_judged_from_its_prepared_truths_sizes_itself_in_its_run(monkeypatch, tmp_path):
    """A site judged under programs compiled ahead (a GPU flow's: its prepare compiles its truths' programs,
    its run computes its truths with them) sizes itself in its run under `QUALIFY`, its sizing draws' truths
    its own: it records the count it sizes unprepared, and raises StaleSeeds where it declares fewer."""
    dew, reference, truth, draw = site()
    sized = seeds_for(reference, draw, LABEL, dew_fn=dew, truth_fn=truth)

    def run(declared: int) -> None:
        store = tmp_path / str(declared)
        with compiled_truths(store, prepare=True, stamp="here"):
            assert_as_exact(dew, reference, draw, LABEL, seeds=declared, truth_fn=truth)
        with monkeypatch.context() as qualifying, compiled_truths(store, prepare=False, stamp="here"):
            qualifying.setenv(QUALIFY, str(tmp_path / "qualified.jsonl"))
            assert_as_exact(dew, reference, draw, LABEL, seeds=declared, truth_fn=truth)

    run(sized)
    with pytest.raises(StaleSeeds):
        run(sized // 2)
    records = [json.loads(line) for line in (tmp_path / "qualified.jsonl").read_text().splitlines()]
    found = [(record["declared"], record["sized"]) for record in records]
    assert found == [(sized, sized), (sized // 2, sized)]
