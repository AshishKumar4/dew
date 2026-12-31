"""The serving engine (`dew.inference.engine.Engine`) and the scoring kind (`dew.inference.scoring`):
a request is scored by the task and weights that admitted it, a step is one pass and a request's rows
carry across steps, a step settles its pass or fails it whole, a turn's bound counts what it drains,
a request's callback may reload from its own step, and a request that waits once closing is seen is
answered."""

import contextlib
import dataclasses
import errno
import functools
import io
import json
import os
import shutil
import sys
import sysconfig
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from jax._src import compilation_cache
from jax._src.compilation_cache_interface import CacheInterface
from jax._src.lru_cache import LRUCache
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec, make_single_device_sharding
from process_support import REPO_ROOT, fresh

from dew.inference import Engine, ScoringRequest, ScoringServer
from dew.inference.engine import checked, reloaded, zero_padded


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


@dataclass(frozen=True)
class Modelled(Named):
    """A scoring task that names the model its passes read (`scoring.ModelScoring`)."""

    model: object = None


@dataclass(frozen=True)
class Reading(Named):
    """A scoring task that answers each row with what `reads` finds in its weights."""

    reads: Callable[[dict], object] = dict

    def forward(self, variables, rows):
        return [(row, self.reads(variables)) for row in rows]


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


def test_a_request_queued_as_its_engine_closes_is_answered_or_refused():
    """A submission racing the engine's close (`Engine.close`) is answered or refused, none left unsettled:
    the turn that finds nothing waiting looks under the fence a submission queues under
    (`Kind.admitting`), so a request let in right after that look, its submitter already calling, is refused
    (row 17435: the look and a queuing raced, and a request queued after the turn found none waiting was
    left unanswered as the engine stopped)."""
    import time

    seen, looked, calling, armed = threading.Event(), threading.Event(), threading.Event(), threading.Event()

    class Watched(ScoringServer):
        @property
        def busy(self) -> bool:
            # This look's arm read before the look is told seen: a look that began before the close was armed
            # stays unhooked.
            hooked = armed.is_set()
            busy = super().busy
            seen.set()
            if hooked and not busy and not looked.is_set():
                # The closing turn's look found nothing waiting: let the submitter in, and give its request
                # a second to queue before the turn reads its look.
                looked.set()
                assert calling.wait(timeout=10)
                deadline = time.monotonic() + 1.0
                while not super().busy and time.monotonic() < deadline:
                    time.sleep(0.01)
            return busy

    server = Watched.from_task(Named("a"), weights(1.0))
    engine = Engine(server)
    engine.start()
    outcome: dict = {}

    def submitted():
        assert looked.wait(timeout=30)
        calling.set()
        try:
            outcome["answer"] = server.submit("x")
        except RuntimeError:
            outcome["refused"] = True

    submitter = threading.Thread(target=submitted, daemon=True)
    submitter.start()
    # Armed once the serving thread's first turn looked and found nothing: its next look is the one the close
    # wakes, after the close marked the engine closed.
    assert seen.wait(timeout=30)
    armed.set()
    closer = threading.Thread(target=engine.close, daemon=True)
    closer.start()
    for thread in (closer, submitter):
        thread.join(timeout=60)
        assert not thread.is_alive()
    assert outcome.get("refused") or outcome["answer"].result(timeout=10) == ("a", "a", "x", 1.0), outcome


def _on_a_thread(function) -> Future:
    """`function()` on a daemon thread of its own, its return or what it raised settling the future: a wait on
    it bounded, and a failure on the thread raised where it is read."""
    settled: Future = Future()

    def run():
        try:
            settled.set_result(function())
        except BaseException as failure:
            settled.set_exception(failure)

    threading.Thread(target=run, daemon=True).start()
    return settled


def test_a_close_racing_a_start_ends_the_thread_it_closed_and_the_start_serves_on():
    """A start (`Engine.start`) racing a close of the idle engine (`Engine.close`) between the close's mark
    and its wait for the serving thread: the close ends the thread it closed (none), the start's thread
    serving on, which answers a request submitted beside it and ends at the next close, each returning
    (row 17494: the close read the started thread and waited for it, which, its engine marked open again,
    served on and never ended)."""
    raced = threading.Event()

    class Racing(Engine):
        def _ended(self, *thread):
            if not raced.is_set():
                # The start's own thread beside the close, bounded: it waits on no lock the close holds.
                raced.set()
                _on_a_thread(self.start).result(timeout=30)
            super()._ended(*thread)

    server = ScoringServer.from_task(Named("a"), weights(1.0))
    engine = Racing(server)
    assert _on_a_thread(engine.close).result(timeout=60) is None and raced.is_set()
    answer = _on_a_thread(lambda: server.submit("x").result(timeout=30)).result(timeout=60)
    assert answer == ("a", "a", "x", 1.0), answer
    assert _on_a_thread(engine.close).result(timeout=60) is None


def test_an_interrupt_at_each_point_of_a_scoring_servers_run_leaves_no_request_unsettled():
    """An interrupt landing at each point of a scoring server's run over three requests, a pass each, leaves
    each answered or settled with it (row 21033's review: one landing as a pass returned left the requests
    after it waiting for ever), among them one landing past the first pass alone."""
    from process_support import an_interrupt_at

    landing, landed, answered = 0, True, set()
    while landed:
        server = ScoringServer(Named("a", width=1), weights(1.0))
        asked = [server.submit(row) for row in "xyz"]
        with an_interrupt_at(landing, ScoringServer.run, ScoringServer._passed,
                             from_held=True) as events, contextlib.suppress(KeyboardInterrupt):
            server.run()
        landed = events[0] > landing
        assert all(each.done() for each in asked), landing
        answered.add(sum(each.exception() is None for each in asked))
        landing += 1
    assert answered == {0, 1, 2, 3}, answered


def test_a_request_queued_before_its_engines_first_start_is_answered_by_a_close_won_instead():
    """A request submitted to a kind before its engine's first start (`Engine.start`), which a close wins
    instead (`Engine.close`), is answered as the close returns, the close serving what was queued before it;
    one submitted after the close is refused, and the engine starts again to serve on (row 17508: the close,
    with no thread serving, ended none and left the request unanswered, its caller waiting past the
    shutdown)."""
    server = ScoringServer.from_task(Named("a"), weights(1.0))
    engine = Engine(server)
    queued = server.submit("x")
    assert _on_a_thread(engine.close).result(timeout=60) is None
    assert queued.done() and queued.result() == ("a", "a", "x", 1.0)
    with pytest.raises(RuntimeError):
        server.submit("y")
    engine.start()
    try:
        assert server.submit("z").result(timeout=30) == ("a", "a", "z", 1.0)
    finally:
        engine.close()


def test_a_reload_takes_a_tree_of_the_served_ones_structure_and_refuses_another_forms_words():
    """A reload whose packed matrix holds words of the served one's shapes but states another encoder's form
    (`NvFp4.form`) is refused before any leaf is cast or copied, the served pair kept: its words would be read
    by the served form, the wrong weights served. Plain mappings stand for the served tree's frozen ones
    wherever they lie, under a list among them."""
    from flax.core import freeze

    from dew.nn.kernels.formats import NvFp4

    def answered(server) -> tuple:
        request = server.submit("x")
        server.run()
        return request.result()

    # One whole 256-deep stage, as a packed matrix holds its depth; the other's weights twice the served.
    matrix = jnp.linspace(-1.0, 1.0, 256 * 16, dtype=jnp.float32).reshape(256, 16)
    held = NvFp4.quantized(matrix)
    other = dataclasses.replace(NvFp4.quantized(2 * matrix), form=bytes(len(held.form)))
    packed = Reading("a", reads=lambda variables: (variables["w"].form.hex(), float(variables["w"].scale)))
    server = ScoringServer.from_task(packed, {"w": held})
    with pytest.raises(ValueError):
        server.reload(dataclasses.replace(packed, name="b"), {"w": other})
    assert answered(server) == ("a", "a", "x", (held.form.hex(), float(held.scale)))

    listed = Reading("a", reads=lambda variables: float(variables["w"][0]["x"]))
    server = ScoringServer.from_task(listed, {"w": [freeze({"x": jnp.float32(1.0)})]})
    server.reload(dataclasses.replace(listed, name="b"), {"w": [{"x": jnp.float32(2.0)}]})
    assert answered(server) == ("b", "b", "x", 2.0)


@dataclass(frozen=True)
class Warmed(Named):
    """Hold a portable price under the same call state the live pass must reuse."""

    warmed: list = field(default_factory=list, compare=False)
    prices: dict = field(default_factory=dict, compare=False)

    def compile_passes(self, variables, passes):
        from dew.decision.walking import _Walk
        from dew.nn.kernels.options import price_context

        self.warmed.extend(list(each) for each in passes)
        price = price_context()
        assert price is not None
        self.prices[price] = variables["w"]
        _Walk().measure(lambda: (self.prices[price_context()],))
        return [len(each) for each in passes]

    def forward(self, variables, rows):
        from dew.nn.kernels.options import price_context

        return super().forward({"w": self.prices[price_context()]}, rows)


def test_a_plan_of_add_and_taken_alone_warms_and_runs_its_passes_as_their_rows_stand():
    """A plan with only `add` and `taken` warms and serves the same rows using the same price key."""
    task = Warmed("a")
    server = ScoringServer.from_task(task, weights(1.0))
    answer = server.submit("xy")
    server.compile_waiting()
    server.run()
    assert task.warmed == [["x", "y"]] and answer.result() == ("a", "a", "xy", 1.0)


@dataclass(frozen=True)
class Threaded(Named):
    """`Named` whose passes compile one program a pass, each warm-up recorded with the thread it ran on, the
    logical axes and matmul precision it compiled under, and the rows of each pass it was handed."""

    warmed: list = field(default_factory=list, compare=False)

    def compile_passes(self, variables, passes):
        self.warmed.append((threading.current_thread() is threading.main_thread(),
                            tuple(nn.get_logical_axis_rules()), jax.config.jax_default_matmul_precision,
                            [list(each) for each in passes]))
        return ["".join(each) for each in passes]


def test_a_warm_up_behind_compiles_the_first_pass_at_once_and_the_rest_behind_the_steps():
    """A warm-up behind (`compile_waiting(behind=True)`) compiles the first pass's program on the caller's
    thread before it returns and every other pass's on a thread of its own, once each, under the caller's
    trace-affecting states and logical axes, so a program compiled behind is the one a step traces; the server
    answers as it does warmed whole, `run` waits on the compiles behind as it ends, and `programs` holds the
    first pass's alone (rows 16020, 16022)."""
    task, rules = Threaded("a", width=2), (("batch", "data"),)
    server = ScoringServer(task, weights(1.0))
    answers = [server.submit(text) for text in ("xy", "zw", "uv")]
    with nn.logical_axis_rules(rules), jax.default_matmul_precision("float32"):
        server.compile_waiting(behind=True)
        assert task.warmed[0] == (True, rules, "float32", [["x", "y"]])
        assert server.programs == ("xy",)
        server.run()
    assert task.warmed[1:] == [(False, rules, "float32", [["z", "w"], ["u", "v"]])]
    assert server.programs == ("xy",)
    assert [answer.result() for answer in answers] == [("a", "a", text, 1.0) for text in ("xy", "zw", "uv")]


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


RESTARTED = """
import collections, json, sys

import jax
import numpy as np
from jax.experimental import checkify
from model_support import serving_task

from dew.decision import Decide
from dew.inference import PagedKV, ScoringServer, Server
from dew.nn.activations import logistic
from dew.nn.kernels.options import answering
from dew.sampling import Sampling
from dew.telemetry.compiles import Compiles

listened = Compiles(None).__enter__()


def traced():
    # The programs Dew's compile point traced: each compile that traced its function (`Span.traced`).
    return len({id(program.span) for program in listened.programs
                if program.span is not None and program.span.traced})

task = Decide.from_pretrained(sys.argv[1], param_dtype="float32")
heard = collections.Counter()
jax.monitoring.register_event_listener(lambda event, **named: heard.update([event]))
served = serving_task(Sampling(), capacity=64)

def opened(task):
    return Server.from_task(task, slots=2, capacity=64, decode_steps=2, cache=PagedKV(page_size=4, pages=12))

server = opened(served)
server.prepare([12])
tickets = [server.submit(prompt, 12, key=key) for key, prompt in enumerate(("1234567", "89", "1234568"))]
server.run()
drawn = [ticket.result().host() for ticket in tickets]
scorer = ScoringServer.from_task(*task.scoring(), ahead=True)
answer = scorer.submit(json.loads(sys.argv[2]))
scorer.run()
drawn = [[each.tokens.tolist(), np.asarray(each.raw_log_probs).tolist()] for each in drawn]
# The same programs over weights that are no numbers, whose steps' checks fail.
broken = opened(served.bind(jax.tree.map(lambda leaf: leaf * np.nan, served.variables)))
broken.submit("1234567", 12, key=0)
try:
    broken.run()
except checkify.JaxRuntimeError as failure:
    drawn.append(str(failure))
# One call asked for its results' shapes, then for them.
half = answering(logistic)
assert half.shapes(jax.numpy.zeros(3)).shape == half(jax.numpy.zeros(3)).shape == (3,)
drawn.append(half(jax.numpy.zeros(3)).tolist())
print(json.dumps({"traced": traced(), "drawn": drawn, "scored": answer.result(),
                  "compiled": heard["/jax/compilation_cache/cache_misses"]}))
"""


def test_a_restarted_server_and_scorer_trace_no_program_and_answer_as_before(tmp_path):
    """A server and a scorer in a new process, over the compilation cache an earlier one left (row 5265): no
    program they run, nor the draw a checkpoint's load is checked against, is traced again, or compiled, and
    every draw, its likelihoods and every score is the earlier process's bit for bit, and a failed check's
    message its own, as are one's that keeps nothing."""
    laya = REPO_ROOT / "tests" / "fixtures" / "laya"
    asked = json.dumps(json.loads((laya / "cases.json").read_text())["quickstart"])
    first, again, alone = (fresh(RESTARTED, str(laya / "tiny"), asked, cache_dir=tmp_path, variables={
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0", "JAX_ENABLE_COMPILATION_CACHE": kept})
        for kept in ("true", "true", "false"))
    assert first["traced"] and first["compiled"]
    assert (again.pop("traced"), again.pop("compiled")) == (0, 0)
    assert again == {name: first[name] for name in again} == {name: alone[name] for name in again}
    assert "check" in again["drawn"][3]


KEPT = """
import functools, json, site, sys

sys.path.insert(0, site.getusersitepackages())
import jax
import witness_forward
from dew.nn.kernels.options import answering
from dew.telemetry.compiles import Compiles

listened = Compiles(None).__enter__()


def traced():
    # The programs Dew's compile point traced: each compile that traced its function (`Span.traced`).
    return len({id(program.span) for program in listened.programs
                if program.span is not None and program.span.traced})

ones = jax.numpy.ones(2)
ran = answering(witness_forward.forward)(ones).tolist()
first = traced()
answering(functools.partial(witness_forward.weighed, ones))(ones)
print(json.dumps([ran, first, traced() - first]))
"""


def test_a_program_is_kept_whole_and_by_all_the_code_that_traces_it(tmp_path):
    """A program of an installed package's code runs as an earlier process traced it, beside one of another
    answer to a fact its trace reads. One entry of JAX's cache holds both, which it evicts whole, so no
    program left of the call's is out of a restart's reach (row 19816). One left in part, by a machine that
    stopped as it was written, is traced again and kept whole; one whose
    package's code is another, its release and arguments the same, is that code's. One that closes over an
    array is traced by each process: naming it would read a model's weights whole. Under a JAX edited where it
    is installed, whose code no manifest names, none kept is read."""
    installed = Path(sysconfig.get_path("purelib", "posix_user", {"userbase": str(tmp_path)}))
    kept, package = tmp_path / "kept", installed / "witness_forward.py"
    (release := installed / "witness-1.0.dist-info").mkdir(parents=True)
    (release / "METADATA").write_text("Metadata-Version: 2.1\nName: witness\nVersion: 1.0\n")
    (release / "top_level.txt").write_text("witness_forward\n")
    settings = {"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0", "PYTHONUSERBASE": str(tmp_path)}

    def run(scale="2"):
        return fresh(KEPT, cache_dir=kept, variables={**settings, "WITNESS_SCALE": scale})

    code = ("import os\n\nfrom dew._facts import traced_fact\n\n\n@traced_fact\ndef scale():\n"
            "    return int(os.environ['WITNESS_SCALE'])\n\n\n"
            "def forward(x):\n    return x * scale() * 1\n\n\n"
            "def weighed(weight, x):\n    return weight * x\n")
    package.write_text(code)
    assert [run(), run("4"), run()] == [[[2.0, 2.0], 1, 1], [[4.0, 4.0], 1, 1], [[2.0, 2.0], 0, 1]]

    def record():
        (held,) = [path for path in kept.glob("dew-*") if path.is_file() and not path.name.endswith("-atime")]
        return held

    record().unlink()
    assert run() == [[2.0, 2.0], 1, 1]
    (part := record()).write_bytes(part.read_bytes()[:-1])
    assert [run(), run()] == [[[2.0, 2.0], 1, 1], [[2.0, 2.0], 0, 1]]
    package.write_text(code.replace("* 1", "* 3"))
    assert run() == [[6.0, 6.0], 1, 1]

    # The same release of JAX, a file of it edited where it is installed.
    code_of_jax = Path(jax.__file__).parent
    for held in (code_of_jax, *code_of_jax.parent.glob("jax-*.dist-info")):
        shutil.copytree(held, installed / held.name, ignore=shutil.ignore_patterns("__pycache__"))
    with (installed / "jax" / "version.py").open("a") as edited:
        edited.write("# edited\n")
    assert run() == [[6.0, 6.0], 1, 1]


class _FullDisk(io.BufferedWriter):
    """A file on a disk with room for its first 100 bytes."""

    def __init__(self, descriptor, mode):
        super().__init__(io.FileIO(descriptor, mode))

    def write(self, value):
        super().write(value[:100])
        self.flush()
        raise OSError(errno.ENOSPC, "No space left on device")


def test_what_is_kept_for_a_restart_stays_until_what_replaces_it_is_there(tmp_path, monkeypatch):
    """In a cache with room for one entry alone, one it takes is kept in place of the last, one it refuses for
    its size leaves the last (row 19839), and so does one the disk has no room to finish (row 19879)."""
    from dew.nn.kernels.restarts import entry, put_entry

    kept = LRUCache(str(tmp_path), max_size=1000)

    def put(what, size=700):
        put_entry(kept, "call", what * size, called="a call")
        return entry(kept, "call", called="a call")[:1]

    assert (put(b"a"), put(b"b")) == (b"a", b"b")
    with pytest.warns(UserWarning):
        assert put(b"c", 2000) == b"b"
    with monkeypatch.context() as full:
        full.setattr(os, "fdopen", _FullDisk)
        assert put(b"d") == b"b"
    assert put(b"e") == b"e"


def test_two_that_keep_beside_one_entry_at_once_lose_neither(tmp_path):
    """Two processes that trace one call under other facts keep both programs, though the second comes to
    write between the first's read of what is kept and its write (row 19972)."""
    from dew.nn.kernels.restarts import entry, merge_entry

    others = []

    def keep(mark, reading=lambda: None):
        def beside(held):
            reading()
            return (held or b"") + mark

        merge_entry(LRUCache(str(tmp_path), max_size=-1), "call", beside, called="a call")

    with ThreadPoolExecutor(1) as pool:
        def another():
            others.append(pool.submit(keep, b"b"))
            # Long enough for one that waits for nobody to have written.
            wait(others, timeout=1)

        keep(b"a", another)
        others[0].result(60)
    assert entry(LRUCache(str(tmp_path), max_size=-1), "call", called="a call") == b"ab"


IN_A_BLOCK = """
import contextlib, json, sys

import jax
import optax
from dew.nn.kernels import generation, options
from dew.telemetry.compiles import Compiles

listened = Compiles(None).__enter__()


def traced():
    # The programs Dew's compile point traced: each compile that traced its function (`Span.traced`).
    return len({id(program.span) for program in listened.programs
                if program.span is not None and program.span.traced})

missed = []
jax.monitoring.register_event_listener(
    lambda event, **_: missed.append(event) if event == "/jax/compilation_cache/cache_misses" else None)
blocks = {"plain": contextlib.nullcontext, "collected": options.collecting, "heard": generation.routes}
block = blocks[sys.argv[1]]
ones, counts = jax.numpy.ones(2), []
missed.clear()
for made in (options.answering, options.program):
    before = traced(), len(missed)
    with block():
        made(optax.huber_loss)(ones)
    counts.append([traced() - before[0], len(missed) - before[1]])
print(json.dumps(counts))
"""


def test_a_program_compiles_one_module_in_whatever_block_it_is_called(tmp_path):
    """A program kept for a restart, compiled first in a block that collects its programs (a training run's,
    whose resume compiles it outside one), is neither traced nor compiled by the next process, and in a block
    that hears what its trace decides is traced there, and compiled no more. A program made without
    `restarted` is traced by each process, and compiled by the first alone."""
    ran = [fresh(IN_A_BLOCK, block, cache_dir=tmp_path,
                 variables={"JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0"})
           for block in ("collected", "plain", "heard")]
    assert ran == [[[1, 1], [1, 1]], [[0, 0], [1, 0]], [[1, 0], [1, 0]]]


AHEAD = """
import json, sys

import jax
import optax
from dew.nn.kernels.options import answering, keeping as hearing
from dew.training.ahead import kept, keeping

ones, compiled = jax.numpy.ones(2), []
if sys.argv[1] == "made":
    with keeping() as programs:
        answering(optax.huber_loss)(ones)
    programs.save(sys.argv[2])
else:
    with kept(sys.argv[2]), hearing(lambda program, *_: compiled.append(program.called)):
        answering(optax.huber_loss)(ones)
print(json.dumps(compiled))
"""


def test_a_file_of_programs_hands_one_kept_for_a_restart_beside_a_cache(tmp_path):
    """A program kept for a restart, saved to a file (`dew.training.ahead.keeping`, which compiles without
    JAX's cache on a CPU), is the program a process that holds the cache looks for: it runs the file's."""
    file = str(tmp_path / "programs")
    made, taken = (fresh(AHEAD, turn, file, cache_dir=tmp_path / "cache") for turn in ("made", "taken"))
    assert (made, taken) == ([], [])


def test_a_program_staged_beside_anothers_compile_is_the_one_its_call_runs():
    """Programs staged while another thread compiles the first of them, over arguments no device holds yet
    (`compile_waiting` beside a scorer's compiles behind), are staged over what that program's call returns:
    the calls after compile none."""
    from dew.nn.kernels.options import answering, compiled_together, keeping

    values, compiling, staged = jnp.ones(5), threading.Event(), threading.Event()
    first, then = answering(optax.huber_loss), answering(optax.l2_loss)
    heard = []

    def compiled(*_):
        compiling.set()
        assert staged.wait(60)

    def called(block, *programs):
        with block:
            value = values
            for program in programs:
                value = program(value)

    # Each on a thread of the pool's own: a call is keyed by the settings its thread holds, and pytest's holds
    # its own.
    with ThreadPoolExecutor(3) as pool:
        owner = pool.submit(called, keeping(compiled), first)
        try:
            assert compiling.wait(60)
            pool.submit(called, compiled_together(), first, then).result(60)
        finally:
            staged.set()
        owner.result(60)
        pool.submit(called, keeping(lambda program, *_: heard.append(program.called)), first, then).result(60)
    assert not heard


class _Full(CacheInterface):
    """JAX's persistent cache on a disk that takes no more of Dew's records."""

    def __init__(self, path):
        self.path = self._path = path

    def get(self, key):
        return None

    def put(self, key, value):
        pass

    def replace(self, key, value):
        raise OSError(errno.ENOSPC, "No space left on device")


def test_calls_compiled_at_once_are_each_answered_where_the_cache_fails_to_keep_one(monkeypatch, tmp_path):
    """Calls compiled at once, under a cache that fails to keep the first for a restart and raises
    (`jax_raise_persistent_cache_errors`): the failure is the block's, and every call of it runs after, none
    waiting on an answer the block never gave (row 19815)."""
    from dew.nn.kernels.options import answering, compiled_together

    loss = answering(optax.huber_loss)

    def together():
        with compiled_together():
            for size in (2, 3):
                loss(jnp.ones(size))

    def ran(call):
        # A thread of its own, which a call left waiting holds and no more.
        answer = Future()

        def run():
            try:
                answer.set_result(call())
            except BaseException as failure:
                answer.set_exception(failure)

        threading.Thread(target=run, daemon=True).start()
        return answer.result(60)

    monkeypatch.setattr(compilation_cache, "_cache", _Full(tmp_path))
    raises = jax.config.jax_raise_persistent_cache_errors
    jax.config.update("jax_raise_persistent_cache_errors", val=True)
    try:
        with pytest.raises(OSError):
            ran(together)
        answers = [ran(lambda size=size: loss(jnp.ones(size))).tolist() for size in (2, 3)]
        assert answers == [[0.5] * 2, [0.5] * 3]
    finally:
        jax.config.update("jax_raise_persistent_cache_errors", raises)


def test_a_thread_that_serves_is_given_pythons_lock_soon_while_programs_compile_behind_it():
    """While programs compile behind a server's steps (`compiled_behind`), two at once here, a thread that
    waits for Python's lock is given it within a tenth of a millisecond, a trace being Python that never
    waits; once the last ends, failed or not, at the interpreter's own interval again (row 19819)."""
    from dew.inference.engine import compiled_behind

    own, held = sys.getswitchinterval(), []
    begun, ends = (threading.Event(), threading.Event()), (threading.Event(), threading.Event())

    def compiling(began, end, failure=None):
        held.append(sys.getswitchinterval())
        began.set()
        assert end.wait(60)
        if failure is not None:
            raise failure

    sys.setswitchinterval(0.003)
    try:
        works = [compiled_behind(contextlib.nullcontext, functools.partial(compiling, *asked), name="behind")
                 for asked in ((begun[0], ends[0]), (begun[1], ends[1], ValueError("no such program")))]
        # Both compiles under way, each on its own thread, before the caller reads the interval.
        assert all(began.wait(60) for began in begun)
        for end, (thread, outcome) in zip(ends, works, strict=True):
            assert sys.getswitchinterval() <= 1e-4
            end.set()
            thread.join(60)
            assert outcome.done()
        assert max(held) <= 1e-4 and sys.getswitchinterval() == 0.003
        with pytest.raises(ValueError):
            works[1][1].result()
        # A collective `compiled_behind` whose entry context raises before `admitting_behind` must still
        # settle `admission.ready` cleanly without hanging the caller and propagate the setup failure.
        class _SetupBoom(RuntimeError):
            pass

        class _FailEntry:
            def __enter__(self):
                raise _SetupBoom("entry setup failed")

            def __exit__(self, *_exc) -> bool:
                return False

        fail_thread, fail_future = compiled_behind(
            _FailEntry, lambda: "never", name="behind-entry-fail", collective=True)
        fail_thread.join(10)
        assert not fail_thread.is_alive() and fail_future.done()
        with pytest.raises(_SetupBoom):
            fail_future.result()
    finally:
        sys.setswitchinterval(own)


ENDS = """
import contextlib, json, threading
from concurrent.futures import ThreadPoolExecutor
from dew.inference.engine import compiled_behind

def compiling():
    # The main thread is ending by now: the launches certified beside a trace go to a pool of their own.
    threading.main_thread().join(1.0)
    with ThreadPoolExecutor(1) as pool:
        print(json.dumps(pool.submit(lambda: "compiled").result()), flush=True)

compiled_behind(contextlib.nullcontext, compiling, name="behind")
"""


def test_a_program_ending_waits_for_what_it_compiles_behind():
    """A program that ends with programs still compiling behind its steps (`compiled_behind`) exits once they
    end, and cleanly: a thread still inside XLA as Python finalizes aborts the process, and one whose compile
    submits to a thread pool still may (`begun_behind`), where Python had closed every pool first."""
    assert fresh(ENDS) == "compiled"


def test_a_tests_end_holds_the_work_dew_runs_behind():
    """A release holding work (`work_held`, the suite's release's, tests/conftest.py) enters once every thread
    the program's end would wait for (`begun_behind`) has ended, one begun meanwhile among them, as a compile
    behind schedules the next, and no work begins until it ends: one still tracing as `jax.clear_caches`
    walked JAX's caches raised "dictionary changed size during iteration"."""
    from dew import _coordination

    go, ended = threading.Event(), []

    def begun(depth: int) -> None:
        def work() -> None:
            go.wait()
            if depth:
                begun(depth - 1)
            ended.append(depth)

        _coordination.begun_behind(work, name=f"behind-{depth}", waiting=lambda: None)

    begun(1)
    threading.Timer(0.1, go.set).start()
    with _coordination.work_held():
        assert sorted(ended) == [0, 1] and not _coordination._WORKING, (ended, _coordination._WORKING)
        later = threading.Thread(target=begun, args=(0,), daemon=True)
        later.start()
        later.join(0.2)
        assert later.is_alive() and sorted(ended) == [0, 1], ended
    later.join()
    _coordination.work_finished()
    assert sorted(ended) == [0, 0, 1], ended


SERVES = """
import json, threading
from dew.inference import Engine, ScoringServer
from test_serving_engine import Named, weights

server = ScoringServer(Named("a"), weights(1.0))
engine = Engine(server)
engine.start()

def asks():
    threading.main_thread().join()
    print(json.dumps(server.submit("ab").result(60)), flush=True)

threading.Thread(target=asks).start()
"""


def test_a_program_ending_serves_the_clients_it_left_running():
    """A program whose main thread returns with a client on another thread, which asks its engine after that:
    Python waits for the client, and the engine answers it before the program's end stops it
    (`stop_at_exit`)."""
    assert fresh(SERVES) == ["a", "a", "ab", 1.0]


def test_a_warm_up_behind_that_fails_raises_from_run_and_a_failed_step_leaves_it_settled():
    """A warm-up behind (`compile_waiting(behind=True)`) holds among `programs` the first pass's program,
    compiled before it returns, and none it compiles behind: a pass whose real compile fails after it lowered
    (a call of a target XLA implements none of) is never held, and `run` raises the failure once its steps
    answer, a lazy server's own compiles behind its first answer (`from_task`) following it, never in its
    place (rows 16020, 16022); a step that raises first is the failure `run` raises, the compiles behind
    settled."""
    failing = ScoringServer.from_task(Lowered("a", width=2), weights(1.0))
    answers = [failing.submit(text) for text in ("ab", "c!")]
    failing.compile_waiting(behind=True)
    with pytest.raises(jax.errors.JaxRuntimeError):
        failing.run()
    assert failing.programs == (("runs", 2),)
    assert [answer.result() for answer in answers] == [("a", "a", "ab", 1.0), ("a", "a", "c!", 1.0)]
    stepped = ScoringServer(Threaded("b", width=1, short=1), weights(1.0))
    stepped.submit("x")
    stepped.submit("y")
    stepped.compile_waiting(behind=True)
    # A pass an output short fails its step (`zip(..., strict=True)`).
    with pytest.raises(ValueError):
        stepped.run()
    assert not any(thread.name == "scoring-compiles-behind" for thread in threading.enumerate())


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


def test_a_dropped_server_frees_its_cache_at_once(caplog):
    """A server nothing names any more frees its cache as its last name goes, not once Python's cycle
    collector runs, so one built over the same name, or a trainer's step after it, has the room: a request's
    callbacks, on its tokens and on its end, that held the server and failed left the log their text alone,
    though a handler keeps each record it is handed (row 19847)."""
    import gc
    import weakref

    from model_support import decoder, initialized

    from dew.inference import Server, TextGeneration
    from dew.sampling import Sampling

    model = decoder("attention").clone(max_seq_len=64)
    server = Server.from_task(TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32)),
                                             sampling=Sampling(temperature=0.0)), slots=2, capacity=64)
    ticket = server.submit([1, 2, 3], 4, key=0)

    def failing(_, held=server):
        raise ValueError(f"no reader for {held.slots} slots")

    ticket.add_tokens_callback(failing)
    ticket.add_done_callback(failing)
    server.run()
    assert sum("no reader for 2 slots" in record.getMessage() for record in caplog.records) > 1
    held = [weakref.ref(leaf) for leaf in jax.tree.leaves(server.cache)]
    assert held
    gc.collect()
    gc.disable()
    try:
        del server, ticket, failing
        assert not any(leaf() is not None for leaf in held)
    finally:
        gc.enable()


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("lies, serves", [((0,), (0,)), ((1,), (0,)), ((1, 0), (0, 1)), ((1, 0), (0,))],
                         ids=["here", "on another device", "in another order", "on fewer devices"])
def test_a_reloaded_leaf_is_cast_once_onto_its_server(lies, serves):
    """A trainer's leaves whole on some devices, reloaded onto the server's: each lands in the served dtype
    and placement, written once and owned, so the trainer's arrays, one of the served dtype on the same
    devices among them, may go as soon as `reloaded` returns. Borrowed, a leaf that lies so already stays
    where it lies, no second copy made."""
    source, target = (NamedSharding(Mesh(np.asarray([jax.devices()[at] for at in held]), ("rows",)),
                                    PartitionSpec()) for held in (lies, serves))
    values = {"kernel": np.arange(32, dtype=np.float32).reshape(4, 8) / 3,
              "same": np.arange(32, dtype=np.float32).reshape(4, 8), "bias": np.ones(8, np.float32)}
    kinds = {"kernel": jnp.bfloat16, "same": jnp.bfloat16}
    trained = {name: jax.device_put(jnp.asarray(value, jnp.bfloat16 if name == "same" else None), source)
               for name, value in values.items()}
    served = {name: jax.device_put(jnp.zeros(value.shape, kinds.get(name)), target)
              for name, value in values.items()}
    owned = reloaded(checked(trained, served), served)
    for leaf in trained.values():
        leaf.delete()
    for name, leaf in owned.items():
        assert (leaf.dtype, leaf.sharding) == (served[name].dtype, target), name
        np.testing.assert_array_equal(leaf, jnp.asarray(values[name]).astype(leaf.dtype))
    again = reloaded(owned, served, borrowed=True)
    assert again["kernel"] is owned["kernel"]


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("scan, stages, runs, beside", [
    ("plain", None, "plain", False), ("scanned", ("stage",), "scanned", False),
    ("plain", (), "scanned", True), ("scanned", ("stage",), "plain", True)],
    ids=["layers", "explicit stages", "stages beside", "explicit single layers beside"])
def test_a_reload_of_a_trainers_wider_weights_forms_no_copy_of_them_first(
        scan, stages, runs, beside, monkeypatch):
    """A bf16 server handed a trainer's fp32 weights, a layer at a time or stacked over two stages, whose axis
    is Auto or Explicit, each stage's layers in one bank or a bank each (`runs`, the scan the trainer reads
    them by), on other devices than the server's or the same, its projection groups held packed and its
    layers each apart or stacked as its scan reads them: as each leaf is written where it is served, no more
    lives than before the reload but the leaves served so far and what one of them is made of (row 19308:
    every leaf was cast first, and every group packed, a second copy of the weights and more; row 19581: and
    every run of layers stacked), of a scoring server's reload alike; and it draws then what a server built on
    those weights draws, as the scoring server holds them."""
    import gc

    from model_support import decoder, initialized
    from serving_support import assert_same_draws

    from dew.inference import Server, TextGeneration
    from dew.nn.backbones.layer_names import scanned_store, stacked_by_stage, stacked_rows
    from dew.nn.kernels import generation
    from dew.nn.projections import projection_groups
    from dew.sampling import Sampling
    from dew.training import MeshSpec

    # Nine layers: two stages of four, stacked, and one before them.
    model = decoder().clone(num_layers=9)

    def rounded(params):
        return jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), params)

    def served(params) -> Server:
        weights = rounded(params)
        if beside:
            weights = jax.device_put(weights, NamedSharding(
                MeshSpec().build(jax.devices()[:2]), PartitionSpec()))
        greedy = TextGeneration(model, weights, sampling=Sampling(temperature=0.0))
        with generation.chosen(layer_scan=scan):
            server = Server.from_task(greedy, slots=2, capacity=model.max_seq_len)
        assert stacked_by_stage(server.variables) == (scan == "scanned")
        return server

    def trained(params):
        """`params` as the trainer holds them."""
        if stages is None:
            return params
        mesh = MeshSpec(stage=2, explicit=stages).build(jax.devices()[:2])
        with generation.chosen(layer_scan=runs):
            (site,) = model.stage_sites(params, 2)
            held = site.view.stage_form("params", dict(params["params"]), stacked_rows)
        assert len(held["stages"]) == (1 if runs == "scanned" else 4)
        return {"params": {name: jax.device_put(tree, NamedSharding(
            mesh, PartitionSpec("stage" if name == "stages" else None))) for name, tree in held.items()}}

    def live() -> int:
        """The bytes of every array that lives."""
        gc.collect()
        return sum(leaf.nbytes for leaf in jax.live_arrays())

    params = initialized(model, key=1)
    changed = trained(params)
    assert projection_groups(model, params)
    server = served(initialized(model))
    scoring = ScoringServer(Modelled("scores", model=model), rounded(initialized(model)))
    ready = jax.block_until_ready

    def handed_over(server, *handed) -> None:
        """`server` reloaded, its bytes taken as each leaf made of several is written."""
        written = []

        def watched(leaf):
            written.append(live())
            return ready(leaf)

        before, sizes = live(), [leaf.nbytes for leaf in jax.tree.leaves(server.variables)]
        with monkeypatch.context() as patched:
            patched.setattr(jax, "block_until_ready", watched)
            server.reload(*handed)
        assert written or stages is None
        # A leaf lives beside the fp32 rows it is made of, twice its bytes.
        assert all(lives <= before + sum(sizes) + 2 * max(sizes) for lives in written)

    handed_over(server, changed)
    built = served(params)
    drawn, alone = (each.submit([1, 2, 3], 4, key=7) for each in (server, built))
    server.run()
    built.run()
    assert_same_draws(drawn.result(), alone.result())

    handed_over(scoring, Modelled("scores", model=model), changed)
    jax.tree.map(np.testing.assert_array_equal, scoring.variables, rounded(params))
    if stages is None:
        with generation.chosen(layer_scan="scanned"):
            scanned = scanned_store(model, params)
        assert stacked_by_stage(scanned)
        handed_over(scoring, Modelled("scores", model=model), scanned)
        jax.tree.map(np.testing.assert_array_equal, scoring.variables, rounded(params))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("lie", ["device", "host", "apart", "apart, served from the host"])
@pytest.mark.parametrize("alone", [2, 0], ids=["last", "first"])
def test_a_bank_of_host_tables_is_reloaded_from_rows_of_any_padding(alone, lie):
    """A served bank of three layers' lookup tables of six rows each, held padded to eight, handed as a
    trainer holds them, two in a bank padded to seven and one, the last or the first, alone at its own six:
    each row is served with zeros past its own, in the served dtype and memory, the bank in another device's
    host memory and the row on the server's own device among them; and a bank that holds a value past them is
    refused."""
    from dew.distributed.held_rows import HeldRows
    from dew.nn.backbones.layer_names import Stacked, StoredRow

    tables = HeldRows(((("bank",), 2, 6, 8),))
    first, second = jax.devices()[:2]
    here, pinned = make_single_device_sharding(first), make_single_device_sharding(second).with_memory_kind(
        "pinned_host")
    lies = here.with_memory_kind("pinned_host") if "served" in lie else here
    served = {"bank": jax.device_put(jnp.zeros((1, 3, 8, 2), jnp.bfloat16), lies)}
    place = {"device": jnp.asarray, "host": np.asarray}.get(lie, lambda row: jax.device_put(row, first))
    banked = place if "apart" not in lie else lambda bank: jax.device_put(bank, pinned)
    rows = np.arange(1.0, 37.0, dtype=np.float32).reshape(3, 6, 2)
    bank = np.pad(np.delete(rows, alone, axis=0), ((0, 0), (0, 1), (0, 0)))

    def handed(bank):
        held = [StoredRow(banked(bank), (0,)), StoredRow(banked(bank), (1,))]
        held.insert(alone, place(rows[alone]))
        return zero_padded(checked({"bank": Stacked(held, (1, 3))}, served, tables), served, tables)

    held = reloaded(handed(bank), served)["bank"]
    assert held.dtype == jnp.bfloat16 and held.sharding == lies
    np.testing.assert_array_equal(np.asarray(held, np.float32),
                                  np.pad(rows, ((0, 0), (0, 2), (0, 0)))[None])
    bank[1, 6] = 1.0
    with pytest.raises(ValueError):
        handed(bank)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("lie", ["here", "on another device", "in another order", "one on the host",
                                 "each on its own", "each on its own, over both",
                                 "one on an Explicit mesh", "one on an Explicit mesh, one elsewhere"])
def test_a_packed_leaf_is_written_from_its_members_wherever_they_lie(lie):
    """A packed leaf handed as its members (`projections.Members`), a packed bank as its members' rows
    (`layer_names.Stacked`), some of them cut from another bank (`StoredRow`), and a leaf of its own: on the
    server's device, on another, over the server's devices in another order (a trainer's mesh of another
    shape, which one program cannot read while it writes the server's), one of them on the host, or each on a
    device of its own (row 19620: one program was handed both), the server's leaf on one or split over both,
    or one on an Explicit mesh (a trainer's), which JAX reads beside no other mesh, over the same devices too.
    Each lands where the server's lies, its values rounded once, and the arrays handed in stay as they
    were."""
    from dew.nn.backbones.layer_names import Stacked, StoredRow
    from dew.nn.projections import Members

    first, second = jax.devices()[:2]

    def over(*devices):
        """Rows split over `devices`, in their order."""
        return NamedSharding(Mesh(np.asarray(devices), ("rows",)), PartitionSpec("rows"))

    alone, both = make_single_device_sharding, over(first, second)
    trained = NamedSharding(Mesh(np.asarray((first, second)), ("rows",), axis_types=(AxisType.Explicit,)),
                            PartitionSpec("rows"))
    # Where the server's leaf lies, some of what it is made of, and the rest.
    here, there, beside = {
        "here": (alone(first),) * 3, "one on the host": (alone(first),) * 3,
        "on another device": (alone(first), alone(second), alone(second)),
        "in another order": (both, over(second, first), over(second, first)),
        "each on its own": (alone(first), alone(second), alone(first)),
        "each on its own, over both": (both, alone(second), alone(first)),
        "one on an Explicit mesh": (both, trained, both),
        "one on an Explicit mesh, one elsewhere": (both, trained, alone(second))}[lie]
    whole = np.arange(40, dtype=np.float32).reshape(4, 10) / 3
    left, right = whole[:, :4], whole[:, 4:]
    members = [jax.device_put(left, there),
               right if lie == "one on the host" else jax.device_put(right, beside)]
    lefts = jax.device_put(np.stack([left, 2 * left]), there)
    bank = Members([Stacked([StoredRow(lefts, (row,)) for row in range(2)], (2, 1)),
                    Stacked([members[1], jax.device_put(2 * right, beside)], (2, 1))])
    handed = {"kernel": Members(members), "bias": jax.device_put(whole, there), "bank": bank}
    truth = {"kernel": whole, "bias": whole, "bank": np.stack([whole, 2 * whole])[:, None]}
    served = {name: jax.device_put(jnp.zeros(value.shape, jnp.bfloat16), here)
              for name, value in truth.items()}
    for name, leaf in reloaded(handed, served).items():
        assert leaf.dtype == jnp.bfloat16 and leaf.sharding == here, name
        np.testing.assert_array_equal(leaf, jnp.asarray(truth[name]).astype(jnp.bfloat16))
    np.testing.assert_array_equal(np.concatenate(members, axis=-1), whole)
