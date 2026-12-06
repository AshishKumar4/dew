"""The cut cross-pass loop's recorded float64 truths (tests/test_cross_pass.py's
`test_a_cut_loops_float64_step_is_its_passes_by_hand`): its passes unrolled by hand from the stack's own
spans (`_messages_by_hand`), their logits and every parameter's gradient in float64, at `CUT_TRUTH_DRAWS`
draws. Its float32 errors no count of draws resolves (row 15084), so its float32 run is recorded nowhere.

    PYTHONPATH=src:.:tests:tools python tools/cross_pass_truths.py <revision>
"""

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "tests"
"""The suite's helpers, which the recorder reads the site's model, draws and passes from as its test does."""
sys.path.insert(0, str(TESTS))

CUT_TRUTH_DRAWS = 3
"""The draws the cut loop's truths are recorded at: a function another function computes differs on every
draw, so a few hold it, and three keep the recording within what git holds (`fetched_fixtures.IN_GIT`)."""


def write_cut_truths(revision: str) -> Path:
    """The cut loop's passes by hand (`test_cross_pass.cut_passes`), their float64 truth alone at
    `CUT_TRUTH_DRAWS` draws (`recorded_references.record_truths`), saved at `test_cross_pass.CUT_TRUTHS`,
    which the test holds Dew's float64 loop to, leaf by leaf (`recorded_truths.assert_truths_as_recorded`)."""
    import jax
    from fetched_fixtures import provenance, save
    from recorded_references import record_truths
    from test_cross_pass import CUT_TRUTHS, CUT_TRUTHS_LABEL, cut_draw, cut_leaves, cut_passes

    looped, draw = cut_draw()
    truth = cut_leaves(cut_passes(looped))

    def evaluate(inputs):
        with jax.enable_x64(new_val=True):
            return None, {name: jax.device_get(value) for name, value in truth(inputs).items()}

    arrays = record_truths(CUT_TRUTHS_LABEL, draw, evaluate, CUT_TRUTH_DRAWS)
    command = f"PYTHONPATH=src:.:tests:tools python tools/cross_pass_truths.py {revision}"
    return save(CUT_TRUTHS, {**arrays, "provenance": provenance(
        "dew tests/test_cross_pass.py _messages_by_hand", revision, "cpu", command, jax=jax.__version__)},
        reference="dew", license="the author's own code")


if __name__ == "__main__":
    print(write_cut_truths(sys.argv[1]))
