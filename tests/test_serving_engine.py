"""The serving engine (`dew.inference.engine.Engine`) and the scoring kind (`dew.inference.scoring`):
a request is scored by the task and weights that admitted it, a step is one pass and a request's rows
carry across steps, a step settles its pass or fails it whole, a turn's bound counts what it drains,
a request's callback may reload from its own step, and a request that waits once closing is seen is
answered."""

import threading
from dataclasses import dataclass

import jax.numpy as jnp

from dew.inference import Engine, ScoringRequest, ScoringServer


@dataclass(frozen=True)
class Named:
    """A scoring task over strings, a row a character, `width` rows a pass: a request's answer names the
    task answering it, the task that laid it out, the request, and the weight its rows scored with;
    `short` gives each pass that many outputs too few."""

    name: str
    short: int = 0
    width: int = 64

    def admit(self, request: str) -> ScoringRequest[str, str]:
        return ScoringRequest(tuple(request), self.name)

    def planned(self) -> "Counted":
        return Counted(self.width)

    def forward(self, variables, rows):
        weight = float(variables["w"])
        return [(row, weight) for row in rows][:len(rows) - self.short]

    def compile(self, variables):
        # Its passes compile nothing.
        return ()

    def answer(self, payload: str, outputs):
        return self.name, payload, "".join(row for row, _ in outputs), *(outputs[0][1:] if outputs else ())


class Counted:
    """A pass of at most `width` rows, taking them one at a time (`Scoring.planned`)."""

    def __init__(self, width: int):
        self.width, self.rows = width, 0

    def add(self, row) -> bool:
        self.rows += 1
        return self.rows <= self.width

    def taken(self) -> int:
        """Every row it holds (`PassPlan.taken`)."""
        return min(self.rows, self.width)


def weights(value: float):
    return {"w": jnp.full((), value, jnp.float32)}


def test_a_requests_callback_reloads_from_inside_its_step():
    """A request's done-callback runs on the serving thread, inside its kind's step, and may reload the
    engine's kind there; the next request is scored by the reloaded pair."""
    server = ScoringServer.from_task(Named("a"), weights(1.0))
    engine = Engine(server)
    reloaded = threading.Event()

    def reload(_):
        engine.reload(lambda: server.reload(Named("b"), weights(2.0)))
        reloaded.set()

    first = server.submit("x")
    first.add_done_callback(reload)
    engine.start()
    try:
        assert first.result() == ("a", "a", "x", 1.0)
        reloaded.wait()
        assert server.submit("y").result() == ("b", "b", "y", 2.0)
    finally:
        engine.close()


@dataclass(frozen=True)
class Formed(Named):
    """`Named` over a packed matrix: each row answered with the form its served matrix states, the encoder
    that packed its words (`NvFp4.form`)."""

    def forward(self, variables, rows):
        return [(row, variables["w"].form.hex()) for row in rows]


def test_a_reload_of_words_another_form_packed_is_refused_and_keeps_the_served_pair():
    """A reload whose packed matrix holds words of the served one's shapes but states another encoder's form
    (`NvFp4.form`, a static field of its node) is refused before any leaf is copied, the served pair kept:
    its words rebuilt into the served node would be read by the served form, the wrong weights served."""
    import dataclasses

    import pytest

    from dew.nn.kernels.formats import NvFp4

    # One whole 256-deep stage, as a packed matrix holds its depth.
    served = NvFp4.quantized(jnp.linspace(-1.0, 1.0, 256 * 16, dtype=jnp.float32).reshape(256, 16))
    other = dataclasses.replace(served, form=bytes(len(served.form)))
    server = ScoringServer.from_task(Formed("a"), {"w": served})
    with pytest.raises(ValueError):
        server.reload(Formed("b"), {"w": other})
    request = server.submit("x")
    server.run()
    assert request.result() == ("a", "a", "x", served.form.hex())
