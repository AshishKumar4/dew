"""The serving engine (`dew.inference.engine.Engine`) and the scoring kind (`dew.inference.scoring`):
a request is scored by the task and weights that admitted it, a step is one pass and a request's rows
carry across steps, a step settles its pass or fails it whole, a turn's bound counts what it drains,
a request's callback may reload from its own step, and a request that waits once closing is seen is
answered."""

import json
import threading
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec
from process_support import REPO_ROOT, fresh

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


@dataclass(frozen=True)
class Modelled(Named):
    """A scoring task that names the model its passes read (`scoring.ModelScoring`)."""

    model: object = None


def weights(value: float):
    return {"w": jnp.full((), value, jnp.float32)}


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


@dataclass(frozen=True)
class Unroomed(Named):
    """`Named` on a device with no room for the programs its server compiles behind its passes."""

    def compile(self, variables):
        raise MemoryError("no room for the programs behind the first pass")


@dataclass(frozen=True)
class Slow(Named):
    """`Named` whose programs compile once `released`, `ended` then set."""

    released: threading.Event = field(default_factory=threading.Event, compare=False)
    ended: threading.Event = field(default_factory=threading.Event, compare=False)

    def compile(self, variables):
        assert self.released.wait(timeout=60)
        self.ended.set()
        return ()


def test_a_closing_engine_ends_every_kinds_compiles_whatever_one_failed_by():
    """An engine closing over a kind whose programs behind its passes do not compile waits for the next
    kind's still compiling, and keeps the failure: it left the second compiling past its own end. Each
    request was answered by then."""
    slow = Slow("b")
    first, second = (ScoringServer.from_task(task, weights(1.0)) for task in (Unroomed("a"), slow))
    engine = Engine(first, second)
    engine.start()
    answers = [server.submit("x") for server in (first, second)]
    assert [answer.result(timeout=60) for answer in answers] == [(name, name, "x", 1.0) for name in "ab"]
    closer = threading.Thread(target=engine.close, daemon=True)
    closer.start()
    closer.join(timeout=0.5)
    assert closer.is_alive() and not slow.ended.is_set()
    slow.released.set()
    closer.join(timeout=60)
    assert not closer.is_alive() and slow.ended.is_set()
    assert isinstance(engine.failure, MemoryError)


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
