"""The step the phases' position main saved under plan 15 holds (`saved_positions_support.hidden_phases`,
tests/fixtures/positions/main-ecb9577e7), alone in its module: a plan keeps a step outside Dew that declares
no identity by its module's bytes (`dew.data.plan.StepIdentity.modules`), so an edit here is a change of what
that saved phase ran, and the position must be saved again at its main (tools/positions_saved_by_main.py)."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Hidden:
    """A record step whose field no repr shows (`repr=False`, as a large table's is): plan 16 on describes
    every field that decides its equality, plan 15 the fields its repr shows, so its phase's identity differs
    by the rule that describes it. Each row as it is."""

    table: tuple[int, ...] = dataclasses.field(default=(1, 2, 3), repr=False)

    def __call__(self, row):
        return row
