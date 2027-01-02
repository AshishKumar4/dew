"""Check 1's recorded references (`reference_error.indexed_recording`, `recordings.whole_recording`,
tools/recorded_references.py's recorder): a recording's draws, sizing and pilots, read back as its live
reference reads them."""


import jax
import numpy as np
import pytest
from reference_error import GateFailure, assert_as_exact, indexed_recording
from test_reference_error import _draw, _lost_term, _product, _reordered

pytestmark = pytest.mark.usefixtures("unqualified")
"""The gate's own tests: their sites are its subjects, declared at the counts they test it at."""


def test_a_recording_judged_is_held_to_dews_own_run_of_the_same_weights(tmp_path):
    """A recording of another library running what Dew exports (`record_case`'s and
    `assert_as_exact_as_recorded`'s `judged`) is the arm check 1 judges, Dew's own run its reference, its
    seeds sized with the two in those places: a library that sums nearer float64 than Dew's run is on par,
    where Dew's run judged against it is not, and an export read one part in ten thousand off is over."""
    from recorded_runs import assert_as_exact_as_recorded
    from tool_support import load

    def draw(seed):
        x, w = _draw(seed)
        return {"x": x, "w": w}

    def read(inputs):
        # The other library's run of the export: the product summed in float64 and rounded once.
        truth = np.asarray(inputs["x"], np.float64) @ np.asarray(inputs["w"], np.float64)
        return {"y": truth.astype(np.float32)}, {"y": truth}

    def dew(dtype, inputs):
        return {"y": np.asarray(inputs["x"], dtype) @ np.asarray(inputs["w"], dtype)}

    def held(name, label, arrays, **roles):
        np.savez(tmp_path / name, **arrays)
        assert_as_exact_as_recorded(tmp_path / name, "site", int(arrays["site.seeds"]), draw, dew, label,
                                    host=True, **roles)

    def recorded(**roles):
        return load("recorded_references").record_case(
            "site", draw, read, store_inputs=False, dew=lambda inputs: dew(np.float32, inputs), **roles)

    judged = recorded(judged=True)
    held("read.npz", "the export read", judged, judged=True)
    with pytest.raises(GateFailure):
        held("reference.npz", "Dew's run judged", recorded())
    with pytest.raises(GateFailure):
        held("off.npz", "an export read off", {**judged, "site.reference.y": judged[
            "site.reference.y"] * np.float32(1 + 1e-4)}, judged=True)


def test_a_recording_kept_as_row_distances_judges_as_the_live_reference_does():
    """A reference recorded as each row's RMS distance from its float64 truth alone (`record_distances`,
    for a recorder whose outputs over the seeds are too large to keep): check 1 over that recording
    passes Dew's same sum in another order and fails Dew's sum with a term lost, as it does against the
    live reference."""
    from tool_support import load

    recorder = load("recorded_references")

    def draw(seed):
        x, w = _draw(seed)
        return {"x": x, "w": w}

    def as_inputs(fn):
        return lambda inputs: fn(inputs["x"], inputs["w"])

    with jax.enable_x64(new_val=True):
        def truth_of(seed):
            return jax.tree.map(np.asarray, _product(*(np.asarray(part, np.float64) for part in _draw(seed))))

        def distances(seed):
            found = np.asarray(_product(*_draw(seed))["y"], np.float64)
            return np.sqrt(np.mean(np.square(found - truth_of(seed)["y"]), axis=1))

        kept = {"y": np.stack([distances(seed) for seed in range(160)])}
        recorded = recorder.record_distances("site", draw, kept, truth_of, {"y": "float32"})
    seeds = int(recorded["site.seeds"])
    assert_as_exact(_reordered, _product, _draw, "live", seeds=seeds)
    drawn, reference, truth = indexed_recording(recorded, "site", seeds, inputs_of=draw,
                                                truth_fn=as_inputs(_product))
    assert_as_exact(lambda index, inputs: as_inputs(_reordered)(inputs), reference, drawn, "reordered",
                    seeds=seeds, truth_fn=truth)
    with pytest.raises(AssertionError) as raised:
        assert_as_exact(lambda index, inputs: as_inputs(_lost_term)(inputs), reference, drawn, "lost term",
                        seeds=seeds, truth_fn=truth)
    assert raised.type is GateFailure
