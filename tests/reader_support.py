"""What an exact reader owes: the position a reader saves, which another restores, reporting what
changed."""

from collections.abc import Callable


def saved_after_one(opened: Callable) -> bytes:
    """The position a reader `opened()` makes saves after its first batch, the reader then closed."""
    reader = opened()
    try:
        next(reader)
        return reader.get_state()
    finally:
        reader.close()


def resumed_changes(reader, position: bytes) -> tuple[str, ...]:
    """What `reader`, restoring `position`, reports changed of the environment its plan saved under
    (`manifest_changes`), the reader then closed; a refused position raises."""
    try:
        reader.set_state(position)
        return reader.manifest_changes
    finally:
        reader.close()
