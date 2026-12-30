"""Write positions that every subsequent Dew of this plan version can resume.

    python tools/positions_saved_by_main.py tests/fixtures/positions/v20 [name ...]

Run at the saving revision with its `tests/saved_positions_support.py`, `tests/saved_steps.py`,
`tests/saved_balances.py`, `tests/saved_balance_steps.py` and `tests/saved_share_reads.py`. Without names,
write all the positions.
"""

import contextlib
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, "tests")

from dew.data.dataset import Checkpointable, Closeable, DataPartition, Loader


def reads() -> dict[str, tuple[Callable[[], Loader], int]]:
    """Each read whose position a test resumes, and the steps it reads before it is saved."""
    import saved_balances
    import saved_code
    import saved_share_reads
    from saved_jax_steps import drawn_rows
    from saved_positions_support import SAVED
    from test_decision_packing import packed_read, phased_read
    from test_step_phases import READ, compile, reused_unnamed_phases

    # A plan holds a step's bytecode, so this Python's positions are its own.
    version = ".".join(map(str, sys.version_info[:2]))
    return {**SAVED, **saved_balances.SAVED, **saved_share_reads.SAVED,
            "decision_packed": (packed_read, 1), "decision_phases": (phased_read, 3),
            **{f"{name}-{version}": (load, 1) for name, load in saved_code.SAVED.items()},
            f"drawn_rows-{version}": (drawn_rows, 1),
            "reused_unnamed_phases": (
                lambda: compile(reused_unnamed_phases(appended=False), read="streamed", loading=READ), 3)}


if __name__ == "__main__":
    out, *names = sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=True)
    held = reads()
    for name in names or held:
        load, count = held[name]
        reader = load().train(DataPartition())
        assert isinstance(reader, Checkpointable) and isinstance(reader, Closeable)
        with contextlib.closing(reader):
            for _ in range(count):
                next(reader)
            state = reader.get_state()
            assert isinstance(state, bytes)
            (Path(out) / f"{name}.position").write_bytes(state)
