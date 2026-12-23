"""A tracker that keeps everything a run reports, for a test to read back, and a run's state as arrays for a
bit-for-bit comparison, whose numbers are finite first."""

import jax
import jax.numpy as jnp
import numpy as np


class RecordingTracker:
    """Every `log` as `(step, scalars)` and every `artifact` as `(step, value)`, in order."""

    def __init__(self):
        self.scalars: list[tuple[int, dict]] = []
        self.artifacts: list[tuple[int, object]] = []

    def log(self, scalars, step):
        self.scalars.append((step, dict(scalars)))

    def artifact(self, value, step):
        self.artifacts.append((step, value))

    def failed(self) -> list[str]:
        """The evaluations the run went on past (`EvaluationFailed`), each its phase, step and traceback."""
        from dew.telemetry.records import EvaluationFailed

        return [f"{value.phase} at {value.step}: {value.traceback}" for _, value in self.artifacts
                if isinstance(value, EvaluationFailed)]


def finite(tree) -> bool:
    """Whether every floating or complex entry of `tree`'s leaves (a value, or a tree of them) is finite, as
    a bit-for-bit comparison needs first: NaN equals NaN to an array comparison that matches NaNs, and an
    infinity equals itself, so two runs or two requests gone to NaN or overflow would pass as one.
    Integers, booleans and text hold none."""
    return all(np.asarray(leaf).dtype.kind not in "fc" or bool(np.all(np.isfinite(np.asarray(leaf))))
               for leaf in jax.tree.leaves(tree))


def bits(state) -> list[np.ndarray]:
    """Every leaf of a run's state on the host, a key as its raw bits, for a bit-for-bit comparison, each
    finite first (`finite`): two runs gone to NaN compare alike bit for bit."""
    held = [np.asarray(jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf)
            for leaf in jax.tree.leaves(state)]
    assert finite(held), "a leaf of the run's state is not finite"
    return held

