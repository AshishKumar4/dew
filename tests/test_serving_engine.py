"""The serving engine (`dew.inference.engine.Engine`) and the scoring kind (`dew.inference.scoring`):
a request is scored by the task and weights that admitted it, a step is one pass and a request's rows
carry across steps, a step settles its pass or fails it whole, a turn's bound counts what it drains,
a request's callback may reload from its own step, and a request that waits once closing is seen is
answered."""

import threading
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import pytest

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
    that packed its words (`NvFp4.form`), and the matrix's tensor scale."""

    def forward(self, variables, rows):
        return [(row, (variables["w"].form.hex(), float(variables["w"].scale))) for row in rows]


def test_a_reload_of_words_another_form_packed_is_refused_and_keeps_the_served_pair():
    """A reload whose packed matrix holds words of the served one's shapes but states another encoder's form
    (`NvFp4.form`, a static field of its node) is refused before any leaf is cast or copied, the served pair
    kept, its form and its weights: its words rebuilt into the served node would be read by the served
    form, the wrong weights served."""
    import dataclasses

    from dew.nn.kernels.formats import NvFp4

    # One whole 256-deep stage, as a packed matrix holds its depth; the other's weights twice the served.
    weights = jnp.linspace(-1.0, 1.0, 256 * 16, dtype=jnp.float32).reshape(256, 16)
    served = NvFp4.quantized(weights)
    other = dataclasses.replace(NvFp4.quantized(2 * weights), form=bytes(len(served.form)))
    server = ScoringServer.from_task(Formed("a"), {"w": served})
    with pytest.raises(ValueError):
        server.reload(Formed("b"), {"w": other})
    request = server.submit("x")
    server.run()
    assert request.result() == ("a", "a", "x", (served.form.hex(), float(served.scale)))


@dataclass(frozen=True)
class Listed(Named):
    """`Named` over a weight held in a mapping in a list (`{"w": [{"x": weight}]}`)."""

    def forward(self, variables, rows):
        return [(row, float(variables["w"][0]["x"])) for row in rows]


def test_a_reload_of_plain_mappings_where_frozen_ones_are_served_is_taken():
    """A reload's plain mappings stand for the served tree's frozen ones wherever they lie, under a list
    among them (`engine.normalized`): its weights served from the next request on."""
    from flax.core import freeze

    server = ScoringServer.from_task(Listed("a"), {"w": [freeze({"x": jnp.float32(1.0)})]})
    server.reload(Listed("b"), {"w": [{"x": jnp.float32(2.0)}]})
    request = server.submit("y")
    server.run()
    assert request.result() == ("b", "b", "y", 2.0)


@dataclass(frozen=True)
class Warmed(Named):
    """`Named` whose passes compile one program a pass, each recorded as the rows it was handed."""

    warmed: list = field(default_factory=list, compare=False)

    def compile_passes(self, variables, passes):
        self.warmed.extend(list(each) for each in passes)
        return [len(each) for each in passes]


def test_a_plan_of_add_and_taken_alone_warms_and_runs_its_passes_as_their_rows_stand():
    """A plan stating `add` and `taken` alone (`Counted`), as every plan of the scoring protocol did before
    a plan could place its own pass (`PlacedPlan`): a server warms each waiting pass and runs it over its
    rows as they stand (`finalized`), answering as before (row 15896: such a plan failed on the `final` it
    does not state)."""
    task = Warmed("a")
    server = ScoringServer.from_task(task, weights(1.0))
    answer = server.submit("xy")
    server.compile_waiting()
    server.run()
    assert task.warmed == [["x", "y"]] and answer.result() == ("a", "a", "xy", 1.0)


@dataclass(frozen=True)
class Threaded(Named):
    """`Named` whose passes compile one program a pass, each warm-up recorded with the thread it ran on and
    the rows of each pass it was handed; `failing` raises from a warm-up off the caller's thread."""

    warmed: list = field(default_factory=list, compare=False)
    failing: bool = False

    def compile_passes(self, variables, passes):
        on_caller = threading.current_thread() is threading.main_thread()
        if self.failing and not on_caller:
            raise RuntimeError("a compile behind failed")
        self.warmed.append((on_caller, [list(each) for each in passes]))
        return ["".join(each) for each in passes]


def test_a_warm_up_behind_compiles_the_first_pass_at_once_and_the_rest_behind_the_steps():
    """A warm-up behind (`compile_waiting(behind=True)`) compiles the first pass's program on the caller's
    thread before it returns and every other pass's on a thread of its own, once each; the server answers
    as it does warmed whole, and `run` waits on the compiles behind as it ends; `programs` holds the first
    pass's alone, a block stating a program another thread compiles by its shapes alone (rows 16020,
    16022)."""
    task = Threaded("a", width=2)
    server = ScoringServer(task, weights(1.0))
    answers = [server.submit(text) for text in ("xy", "zw", "uv")]
    server.compile_waiting(behind=True)
    assert task.warmed[0] == (True, [["x", "y"]])
    assert server.programs == ("xy",)
    server.run()
    assert sorted(task.warmed[1:]) == [(False, [["z", "w"], ["u", "v"]])]
    assert server.programs == ("xy",)
    assert [answer.result() for answer in answers] == [("a", "a", text, 1.0) for text in ("xy", "zw", "uv")]


def test_a_warm_up_behind_that_fails_raises_from_run_and_a_failed_step_leaves_it_settled():
    """A warm-up behind whose compile fails raises that failure from `run`, once its steps are done, a lazy
    server's own compiles behind its first answer (`from_task`) following it, never in its place; a step
    that raises first is the failure `run` raises, the compiles behind settled (row 16020)."""
    failing = ScoringServer.from_task(Threaded("a", width=1, failing=True), weights(1.0))
    answers = [failing.submit(text) for text in ("x", "y")]
    failing.compile_waiting(behind=True)
    with pytest.raises(RuntimeError):
        failing.run()
    assert [answer.result() for answer in answers] == [("a", "a", "x", 1.0), ("a", "a", "y", 1.0)]
    stepped = ScoringServer(Threaded("b", width=1, short=1), weights(1.0))
    stepped.submit("x")
    stepped.submit("y")
    stepped.compile_waiting(behind=True)
    # A pass an output short fails its step (`zip(..., strict=True)`).
    with pytest.raises(ValueError):
        stepped.run()
    assert not any(thread.name == "scoring-compiles-behind" for thread in threading.enumerate())


@dataclass(frozen=True)
class Lowered(Named):
    """`Named` whose passes each compile a Dew program (`options.program`) under one block: a pass holding
    `!` a call of a target XLA implements none of, which lowers and fails as it compiles."""

    def compile_passes(self, variables, passes):
        from dew.nn.kernels.options import compiled_together, program

        def failing(x):
            return jax.ffi.ffi_call("dew_no_such_target", jax.ShapeDtypeStruct(x.shape, x.dtype))(x)
        with compiled_together():
            for each in passes:
                program(failing if "!" in each else (lambda x: x + 1))(jnp.ones(len(each)))
        return [("fails" if "!" in each else "runs", len(each)) for each in passes]


def test_a_warm_up_behind_holds_its_first_passs_program_alone_and_run_raises_a_failed_compile():
    """A warm-up behind (`compile_waiting(behind=True)`) holds among `programs` the first pass's program,
    compiled before it returns, and none of those it compiles behind: a pass whose real compile fails after
    it lowered (a call of a target XLA implements none of) is never held, and `run` raises the failure once
    its steps answer (row 16022)."""
    server = ScoringServer(Lowered("a", width=2), weights(1.0))
    answers = [server.submit(text) for text in ("ab", "c!")]
    server.compile_waiting(behind=True)
    with pytest.raises(jax.errors.JaxRuntimeError):
        server.run()
    assert server.programs == (("runs", 2),)
    assert [answer.result() for answer in answers] == [("a", "a", "ab", 1.0), ("a", "a", "c!", 1.0)]


def test_a_warm_up_within_a_block_compiling_at_once_is_refused():
    """A warm-up compiles its programs before it returns, or behind its steps on a thread of its own: within
    a block compiling calls at once (`compiled_together`), which compiles nothing before it ends and whose
    calls a thread of its context would share, it is refused, whole or behind, holding no program
    (row 16022)."""
    from dew.nn.kernels.options import compiled_together

    server = ScoringServer(Lowered("a", width=1), weights(1.0))
    server.submit("a")
    with compiled_together():
        for behind in (False, True):
            with pytest.raises(ValueError):
                server.compile_waiting(behind=behind)
    assert server.programs == ()
