"""Native verl interop against fixtures verl 12ebe0c itself wrote.

`tools/verl_interop_reference.py` produced both files in an isolated env:
`verl_gsm8k_tool_agent.parquet` is the first rows of verl's
`gsm8k_tool_agent_loop.py` preprocessing, and `verl_native.json` holds two
`AgentLoopOutput` trajectories dumped as
verl dumps them (a tool loop with routing, a video single turn with its SGLang
processor payload), their `as_dict` tensors and the model's field names.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from dew.objectives.rl.sessions import SUPPORT_KEY, Call, Session, Status, Transcript, pack
from dew.objectives.rl.verl import from_verl, to_verl

FIXTURES = Path(__file__).parent / "fixtures/rl"
NATIVE = json.loads((FIXTURES / "verl_native.json").read_text())


def read(row):
    return bytes(row[row != 0].astype(np.uint8)).decode("utf-8")


def native_rows():
    return [output["wire"] for output in NATIVE["outputs"]]


@pytest.mark.parametrize("count", [0, -1, 3])
def test_a_session_that_spans_no_rows_or_more_than_remain_is_refused(count):
    """A row Dew wrote names how many rows its session spans; a count of
    none, below none, or past the rows given is refused rather than read
    (a count of none once never advanced and read forever)."""
    rows = json.loads(json.dumps(to_verl(from_verl(native_rows(), media=True))))
    assert [row["extra_fields"]["dew"]["chains"] for row in rows] == [1, 1]
    rows[0]["extra_fields"]["dew"]["chains"] = count
    with pytest.raises(ValueError):
        from_verl(rows, media=True)


def test_rollouts_round_trip_through_verl_rows_losslessly():
    """Dew's own metadata restores what verl's fields lack: identity,
    status, finish reasons, versions, step rewards, transcripts and the sampling support,
    across a rollout whose token history or routing broke the strict chain
    (three rows), and packs to the same batch under either credit."""
    routed = np.arange(4 * 2 * 2).reshape(4, 2, 2) % 5
    calls = (
        Call(
            (1, 2), (3, 4), (-0.5, -0.25), "tool_calls", 3, routed_experts=routed[:3], support=((3, 9), (4,))
        ),
        Call((1, 2, 3, 4, 7), (8,), (-1.0,), "length", 4, routed_experts=routed[:, :, :].repeat(2, 0)[:5]),
        Call((5, 6), (2,), (-0.125,), "stop", 4, reward=0.75, transcript=Transcript(
            ({"role": "user", "content": "go on"},),
            {"role": "assistant", "content": "done", "tool_calls": [{"id": "a", "type": "function"}]})),
    )
    rollout = Session("task", "g", 1, 2, calls, Status.COMPLETED, 0.5, {"tests": 0.5}, "log://1")
    failed = Session("task", "g", 2, 0, (Call((1,), (2,), (-3.0,), "abort", 4),), Status.INFRA_ERROR, None)
    rows = json.loads(json.dumps(to_verl([rollout, failed])))
    assert len(rows) == 4
    assert (
        rows[0]["extra_fields"]["min_global_steps"] == 3 and rows[0]["extra_fields"]["max_global_steps"] == 3
    )
    assert rows[1]["extra_fields"]["min_global_steps"] == rows[1]["extra_fields"]["max_global_steps"] == 4
    restored = [trajectory.session for trajectory in from_verl(rows)]
    assert restored == [rollout, failed]
    other = Session("task", "g", 3, 0, (Call((1, 2), (3,), (-0.5,), "stop", 4, reward=0.25),),
                    Status.COMPLETED, 0.0)
    again = [trajectory.session for trajectory in from_verl(json.loads(json.dumps(to_verl([other]))))]
    assert again == [other]
    for credit in ("session", "turn"):
        packed = pack([rollout, other], 16, support_capacity=4, credit=credit)
        for key, value in pack([*restored[:1], *again], 16, support_capacity=4, credit=credit).items():
            np.testing.assert_array_equal(value, packed[key], err_msg=f"{credit} {key}")
        assert np.any(packed["advantages"] != 0)
    assert SUPPORT_KEY in pack(restored[:1], 16, support_capacity=4)
