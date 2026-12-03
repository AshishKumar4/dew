"""Check 1's recorded references (`reference_error.indexed_recording`, `recordings.whole_recording`,
tools/recorded_references.py's recorder): a recording's draws, sizing and pilots, read back as its live
reference reads them."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import GateFailure, assert_as_exact, declared_seeds, indexed_recording
from test_reference_error import _draw, _lost_term, _product, _reordered

pytestmark = pytest.mark.usefixtures("unqualified")
"""The gate's own tests: their sites are its subjects, declared at the counts they test it at."""


def _tiny_row_recording(live):
    """A recording's draw and evaluation of `live` (`_tiny_row`'s reference): each seed's inputs by name,
    and the reference's float32 outputs beside their float64 truth."""
    def draw(seed):
        x, w = _draw(seed)
        return {"x": x, "w": w}

    def evaluate(inputs):
        with jax.enable_x64(new_val=False):
            reference = jax.tree.map(np.asarray, live(inputs["x"], inputs["w"]))
        truth = jax.tree.map(np.asarray, live(*(np.asarray(inputs[n], np.float64) for n in ("x", "w"))))
        return reference, truth
    return draw, evaluate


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


def test_a_recording_read_for_some_of_its_leaves_judges_them_alone():
    """A summarized recording read for some of its leaves (`indexed_recording(..., leaves=)`) holds those
    leaves' evidence and sketches, its pilots' too, and every entry the recording shares: its reference
    gives those leaves alone, at a verdict seed and a pilot's, and check 1 judges them over it; a leaf the
    recording lacks is refused."""
    from tool_support import load

    from dew.parity import SIZING_FROM

    recorder = load("recorded_references")

    @jax.jit
    def both(x, w):
        y = jnp.dot(x, w, precision="highest")
        return {"y": y, "z": 2 * y}

    def one(inputs):
        return {"y": both(inputs["x"], inputs["w"])["y"]}

    draw, evaluate = _tiny_row_recording(both)
    with jax.enable_x64(new_val=True):
        whole = recorder.record_case("site", draw, evaluate, summary=True)
        recorded = recorder.with_pilots("site", whole, [recorder.record_shard(
            "site", draw, evaluate, range(SIZING_FROM, SIZING_FROM + 16))])
        seeds = int(recorded["site.seeds"])
        drawn, reference, truth = indexed_recording(recorded, "site", seeds, inputs_of=draw, truth_fn=one,
                                                    leaves=("y",))
        for seed in (0, SIZING_FROM):
            assert set(reference(*drawn(seed))) == {"y"}
        with pytest.raises(ValueError):
            indexed_recording(recorded, "site", seeds, inputs_of=draw, truth_fn=one, leaves=("y", "w"))
    assert_as_exact(lambda index, inputs: one(inputs), reference, drawn, "leaves", seeds=seeds,
                    truth_fn=truth)


def _squared_case(first: int):
    """A recording test's draw, 64 normal fp32 values a seed from `first` on, and its evaluation: the
    reference's `x x - 1` in fp32 beside its float64 truth."""
    def draw(seed):
        return {"x": np.random.default_rng(first + seed).normal(size=(64,)).astype(np.float32)}

    def evaluate(inputs):
        x = inputs["x"]
        return {"y": x * x - np.float32(1)}, {"y": x.astype(np.float64) ** 2 - 1}

    return draw, evaluate


def test_a_recording_declares_the_count_its_recorded_reference_resolves(tmp_path):
    """tools/recorded_references.py records a reference over the seeds its own recording resolves, and
    their redraw; check 1 then judges Dew against the recording by its index."""
    from tool_support import load

    recorder = load("recorded_references")

    draw, evaluate = _squared_case(100)

    def squared(inputs):
        return {"y": inputs["x"] * inputs["x"] - 1}

    recorded = recorder.record_case("site", draw, evaluate)
    seeds = int(recorded["site.seeds"])
    assert seeds >= 8 and len(recorded["site.input.x"]) == 5 * seeds
    path = tmp_path / "recorded.npz"
    np.savez(path, **recorded)
    assert declared_seeds(path) == {"site": seeds}
    with np.load(path) as stored:
        draw_recorded, reference, truth = indexed_recording(dict(stored), "site", seeds)
        assert_as_exact(jax.jit(lambda index, inputs: squared(inputs)), reference, draw_recorded, "recorded",
                        seeds=seeds, truth_fn=truth)
        with pytest.raises(AssertionError):
            assert_as_exact(lambda index, inputs: {"y": jnp.asarray(inputs["x"]) ** 2}, reference,
                            draw_recorded, "recorded with its subtraction missing", seeds=seeds,
                            truth_fn=truth)


def test_a_recording_of_outputs_alone_draws_its_inputs_again(tmp_path):
    """A generator's seeded draw, called again by the test (`inputs_of`), stands in for recorded inputs:
    the recording holds the outputs alone and is judged as one that holds both. A draw that changed since
    the recording is refused by its digest, as is `inputs_of` on a recording with no digest."""
    from tool_support import load

    recorder = load("recorded_references")

    draw, evaluate = _squared_case(300)

    def squared(inputs):
        return {"y": inputs["x"] * inputs["x"] - 1}

    recorded = recorder.record_case("site", draw, evaluate, store_inputs=False)
    assert not any(name.startswith("site.input.") for name in recorded)
    seeds = int(recorded["site.seeds"])
    with pytest.raises(AssertionError):
        indexed_recording(recorded, "site", seeds)
    drawn, reference, truth = indexed_recording(recorded, "site", seeds, inputs_of=draw)
    assert_as_exact(jax.jit(lambda index, inputs: squared(inputs)), reference, drawn, "drawn again",
                    seeds=seeds, truth_fn=truth)
    changed, _, _ = indexed_recording(recorded, "site", seeds, inputs_of=lambda seed: draw(seed + 1))
    with pytest.raises(AssertionError):
        changed(0)
    undigested = {name: value for name, value in recorded.items() if name != "site.input_digest"}
    with pytest.raises(AssertionError):
        indexed_recording(undigested, "site", seeds, inputs_of=draw)


