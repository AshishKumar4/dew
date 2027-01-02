"""What a run's tracker keeps of the artifacts an evaluation reports: every one it reports at a step, each
whole."""

import json
from pathlib import Path

import numpy as np


def test_an_mlflow_run_keeps_every_preview_of_a_step_and_each_arrays_whole(tmp_path):
    """Two validation splits' samples at one step and a scoring's token scores reach the run's MLflow
    artifacts, none written over another: the samples of each split, and the scores' losses, weights and
    correctness, from which token accuracy is read again."""
    from mlflow.tracking import MlflowClient

    from dew.artifacts import TextSamples, TokenScores
    from dew.training import MLflowTracker

    uri = f"sqlite:///{tmp_path / 'runs.db'}"
    MlflowClient(uri).create_experiment("previews", artifact_location=(tmp_path / "artifacts").as_uri())
    tracker = MLflowTracker("previews", uri=uri)
    for prompt in ("first split", "second split"):
        tracker.artifact(TextSamples(np.arange(4)[None], prompt=prompt), 3)
    correct = np.asarray([[True, False, True], [False, False, True]])
    tracker.artifact(TokenScores(np.ones((2, 3)), np.ones((2, 3)), correct), 3)
    client, run = tracker.run
    tracker.close()
    (tmp_path / "kept").mkdir()
    kept = Path(client.download_artifacts(run, "previews", str(tmp_path / "kept")))
    prompts = sorted(json.loads(path.read_text())["prompt"] for path in kept.rglob("*.json"))
    assert prompts == ["first split", "second split"]
    (scores,) = kept.rglob("*.npz")
    with np.load(scores) as held:
        assert sorted(held) == ["correct", "losses", "weights"]
        np.testing.assert_array_equal(held["correct"], correct)
