"""Strict prefix merge and packing of engine-sourced rollouts.

Rollouts are generated with a known chain structure: a call either appends
to the full history so far (it must merge) or rewrites some id of it (it
must split). The packed batch is then read back through its segment ids and
positions alone and compared with that structure.
"""

import numpy as np
import pytest
from reference_error import assert_fp32_reduction_bound

from dew.objectives.rl.sessions import (
    IDS_KEY,
    RESPONSE_MASK_KEY,
    SESSION_INDEX_KEY,
    Call,
    Session,
    Status,
    advantages,
    pack,
    packed_rows,
    session_metrics,
)


@pytest.mark.parametrize("truncation, expected", [
    ("mask", [.5, -.5, 0, 0]),       # the truncation takes no row and no baseline
    ("score", [-1, -2, 3, 0]),   # it trains on its reward 5: baseline 2
    ("zero", [2 / 3, -1 / 3, -1 / 3, 0]),  # it trains on 0: baseline 1/3
])
def test_the_truncation_policy_decides_whether_a_truncation_trains_and_on_what_reward(truncation, expected):
    call = Call((1, 2), (3,), (-.1,), "stop", 0)
    sessions = [Session("t", "g", 0, 0, (call,), Status.COMPLETED, 1.0),
                Session("t", "g", 1, 0, (call,), Status.AGENT_ERROR, 0.0),
                Session("t", "g", 2, 0, (call,), Status.TRUNCATED, 5.0),
                Session("t", "g", 3, 0, (call,), Status.INFRA_ERROR, None)]
    # Each trained reward less its group's float32 mean: a mean of n rewards and one difference, each
    # rounding within float32's reduction bound of every reward's magnitude.
    rewards = [1.0, 0.0, 5.0]
    assert_fp32_reduction_bound(np.concatenate(advantages(sessions, "mean", truncation=truncation)), expected,
                                2 * sum(map(abs, rewards)), len(rewards) + 1)
    batch = pack(sessions, 3, estimator="mean", truncation=truncation)
    trained = {0, 1} if truncation == "mask" else {0, 1, 2}
    assert set(np.unique(batch[SESSION_INDEX_KEY][batch[RESPONSE_MASK_KEY] > 0])) == trained
    assert packed_rows(sessions, 3, truncation=truncation) == batch[IDS_KEY].shape[0]
    metrics = session_metrics(sessions, batch, truncation=truncation)
    # The trained rewards' float64 mean, as their sum over their count: exactly these quotients.
    assert metrics["reward/mean"] == {"mask": 1 / 2, "score": 6 / 3, "zero": 1 / 3}[truncation]
    assert ("masked/truncated" in metrics) == (truncation == "mask")
