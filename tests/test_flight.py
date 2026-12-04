"""First-person gate racing (`dew.rl.flight`), each rule held to a float64 NumPy transcription of it apart
from Dew's code: a step's reward, passages, crashes, finishes and termination over drawn paths through,
beside, alongside and around the gates and the pillars; the commands' throttle, rates and latency; the
camera as HyperDrone builds it from a mounted frame, and its image's development; the teacher's view
of the next gates and the nearest pillars; and the courses of every family, their gates and pillars, over
the draws their generators make. Hand-built steps near a gate and a pillar hold the passing and
striking rules themselves; the courses keep their families' shapes; a drone left to hover flies and is not
cut short; and a batch of races restarts only the drones it is told to."""


import jax
import pytest

from dew.rl.flight import GateRace, Racing

LOW, HIGH, TOP = 1.0, 15.0, 20.0
"""A chain's heights in metres: its gates stay between LOW and HIGH, a crowded one lifted up to TOP."""
ACROSS, HEIGHT, LIFT = 3.0, 2.5, 3.0
"""A gate crowds a later one within ACROSS metres across and HEIGHT in height, which climbs LIFT above it."""


def test_a_races_programs_compile_under_the_options_the_run_holds_open():
    """A race compiles its programs through Dew's compile point, so under an option the run holds open
    (`compiled_with`, the accuracy gate's seam) that XLA does not know it is refused, as any program of
    Dew's is (row 3408: its programs were bare outer programs, which took no option)."""
    from dew.nn.kernels.options import compiled_with

    with compiled_with({"xla_dew_no_such_option": True}):
        race = GateRace(None, Racing(), views=("state", "passed"), count=4)
        with pytest.raises(jax.errors.JaxRuntimeError):
            race.reset(0)


