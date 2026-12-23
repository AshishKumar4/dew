"""The serving engine (`dew.inference.engine.Engine`) and the scoring kind (`dew.inference.scoring`):
a request is scored by the task and weights that admitted it, a step is one pass and a request's rows
carry across steps, a step settles its pass or fails it whole, a turn's bound counts what it drains,
a request's callback may reload from its own step, and a request that waits once closing is seen is
answered."""

import threading
from concurrent.futures import Future
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_support import fresh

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
    among them (`engine.checked`): its weights served from the next request on."""
    from flax.core import freeze

    server = ScoringServer.from_task(Listed("a"), {"w": [freeze({"x": jnp.float32(1.0)})]})
    server.reload(Listed("b"), {"w": [{"x": jnp.float32(2.0)}]})
    request = server.submit("y")
    server.run()
    assert request.result() == ("b", "b", "y", 2.0)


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
    """`Named` whose passes compile one program a pass, each warm-up recorded with the thread it ran on and
    the rows of each pass it was handed."""

    warmed: list = field(default_factory=list, compare=False)

    def compile_passes(self, variables, passes):
        on_caller = threading.current_thread() is threading.main_thread()
        self.warmed.append((on_caller, [list(each) for each in passes]))
        return ["".join(each) for each in passes]


@dataclass(frozen=True)
class Stated(Named):
    """`Named` whose passes' warm-ups record the logical axes and the matmul precision they compile under."""

    warmed: list = field(default_factory=list, compare=False)

    def compile_passes(self, variables, passes):
        from flax import linen as nn

        self.warmed.append((tuple(nn.get_logical_axis_rules()), jax.config.jax_default_matmul_precision))
        return ["".join(each) for each in passes]


def test_a_warm_up_behind_compiles_every_pass_under_its_callers_states():
    """A warm-up behind (`compile_waiting(behind=True)`) compiles its passes behind under its caller's
    trace-affecting states and logical axes (`dew._cache.carried`), as it compiles its first pass on the
    caller's thread: a program compiled behind is the one a step traces, as a startup task's is
    (`Startup.beside`)."""
    from flax import linen as nn

    rules = (("batch", "data"),)
    task = Stated("a", width=1)
    server = ScoringServer(task, weights(1.0))
    answers = [server.submit(text) for text in ("x", "y")]
    with nn.logical_axis_rules(rules), jax.default_matmul_precision("float32"):
        server.compile_waiting(behind=True)
        server.run()
    assert task.warmed == [(rules, "float32")] * 2, task.warmed
    assert [answer.result() for answer in answers] == [("a", "a", text, 1.0) for text in ("x", "y")]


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


ENDS = """
import contextlib, json, time
from dew.inference.engine import compiled_behind

def compiling():
    time.sleep(1.0)
    print(json.dumps("compiled"), flush=True)

compiled_behind(contextlib.nullcontext, compiling, name="behind")
"""


def test_a_program_ending_waits_for_what_it_compiles_behind():
    """A program that ends with programs still compiling behind its steps (`compiled_behind`) exits once they
    end, and cleanly: a thread still inside XLA as Python finalizes aborts the process."""
    assert fresh(ENDS) == "compiled"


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


def test_a_dropped_server_frees_its_cache_at_once():
    """A server nothing names any more frees its cache as its last name goes, not once Python's cycle
    collector runs, so one built over the same name, or a trainer's step after it, has the room."""
    import gc
    import weakref

    from model_support import decoder, initialized

    from dew.inference import Server, TextGeneration
    from dew.sampling import Sampling

    model = decoder("attention").clone(max_seq_len=64)
    server = Server.from_task(TextGeneration(model, initialized(model, jnp.ones((1, 4), jnp.int32)),
                                             sampling=Sampling(temperature=0.0)), slots=2, capacity=64)
    server.submit([1, 2, 3], 4, key=0)
    server.run()
    held = [weakref.ref(leaf) for leaf in jax.tree.leaves(server.cache)]
    assert held
    gc.collect()
    gc.disable()
    try:
        del server
        assert not any(leaf() is not None for leaf in held)
    finally:
        gc.enable()


def test_a_reload_writes_each_leaf_once_into_the_format_its_server_reads():
    """`engine.reloaded` places each leaf straight into its server's format (`formats`, a one-row server's
    depth-contiguous kernels), cast to the served dtype in that one write: a trainer's fp32 kernel lands in
    the served bf16 in the served layout, owned, the incoming leaf left as it was; borrowed, a leaf of the
    served dtype laid out so already (`laid_formats`, as its server reads them) stays where it lies, no second
    copy made."""
    from jax.experimental.layout import Format, Layout

    from dew.inference.engine import checked, laid_formats, reloaded

    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    served = {"kernel": jax.device_put(jnp.zeros((4, 8), jnp.bfloat16), sharding),
              "bias": jax.device_put(jnp.zeros((8,), jnp.float32), sharding)}
    trained = {"kernel": jax.device_put(jnp.arange(32, dtype=jnp.float32).reshape(4, 8) / 3, sharding),
               "bias": jax.device_put(jnp.ones((8,), jnp.float32), sharding)}
    laid = Format(Layout((0, 1)), sharding)
    formats = {"kernel": laid, "bias": None}
    owned = reloaded(checked(trained, served), served, formats=formats)
    kernel = owned["kernel"]
    assert kernel.dtype == jnp.bfloat16 and kernel.format.layout.major_to_minor == (0, 1)
    np.testing.assert_array_equal(kernel, trained["kernel"].astype(jnp.bfloat16))
    assert trained["kernel"].dtype == jnp.float32

    placed = laid_formats(owned, formats)
    assert reloaded(owned, served, borrowed=True, formats=placed)["kernel"] is kernel


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("scan", ["scanned", "plain"])
@pytest.mark.parametrize("stages, runs, beside", [
    (None, "plain", False), ((), "scanned", False), (("stage",), "scanned", False), ((), "scanned", True),
    (("stage",), "plain", True)], ids=["layers", "stages", "explicit stages", "stages beside",
                                       "explicit single layers beside"])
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

    from jax.sharding import NamedSharding, PartitionSpec
    from model_support import decoder, initialized
    from serving_support import assert_same_draws

    from dew.inference import Server, TextGeneration
    from dew.nn.backbones.layer_names import stacked_by_stage, stacked_rows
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

    def reloaded(server, *handed) -> None:
        """`server` reloaded, its bytes taken as each leaf made of several is written."""
        written = []

        def watched(leaf):
            written.append(live())
            return ready(leaf)

        before, sizes, parts = live(), *([leaf.nbytes for leaf in jax.tree.leaves(tree)]
                                         for tree in (server.variables, handed[-1]))
        with monkeypatch.context() as patched:
            patched.setattr(jax, "block_until_ready", watched)
            server.reload(*handed)
        assert written or stages is None
        # A layer served apart is made of its stage's whole bank.
        assert all(lives <= before + sum(sizes) + max(*sizes, *parts) for lives in written)

    reloaded(server, changed)
    built = served(params)
    drawn, alone = (each.submit([1, 2, 3], 4, key=7) for each in (server, built))
    server.run()
    built.run()
    assert_same_draws(drawn.result(), alone.result())

    reloaded(scoring, Modelled("scores", model=model), changed)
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
    from jax.sharding import make_single_device_sharding

    from dew.distributed.held_rows import HeldRows
    from dew.inference import engine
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
        checked = engine.checked({"bank": Stacked(held, (1, 3))}, served, tables)
        return engine.zero_padded(checked, served, tables)

    held = engine.reloaded(handed(bank), served)["bank"]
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
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec, make_single_device_sharding

    from dew.inference.engine import reloaded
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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("held", [2, 1], ids=["another order", "fewer devices"])
def test_a_reloaded_leaf_outlives_the_one_handed_in_where_both_hold_a_device(held):
    """A trainer's leaf of the served dtype, whole on each of two devices, reloaded onto the same two in
    another order or onto one of them: the server owns what it serves, so the trainer's array may go as soon
    as `reloaded` returns."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.inference.engine import reloaded

    first, second = jax.devices()[:2]

    def whole(*devices):
        return NamedSharding(Mesh(np.asarray(devices), ("rows",)), PartitionSpec())

    values = np.arange(32, dtype=np.float32).reshape(4, 8)
    trained = jax.device_put(jnp.asarray(values, jnp.bfloat16), whole(second, first))
    target = whole(*(first, second)[:held])
    served = jax.device_put(jnp.zeros((4, 8), jnp.bfloat16), target)
    kept = reloaded({"kernel": trained}, {"kernel": served})["kernel"]
    trained.delete()
    assert kept.sharding == target
    np.testing.assert_array_equal(kept, values)


@pytest.mark.mesh(devices=2)
def test_a_reload_moves_a_leaf_committed_to_other_devices_once_cast():
    """A trainer's fp32 leaf committed to devices the server's leaf is not on (a CPU checkpoint, a disjoint
    device set) reloads cast where it lies and moved once into the served dtype, placement and layout
    (`engine.reloaded`), as one on the server's devices is cast into them in one program."""
    from jax.experimental.layout import Format, Layout

    from dew.inference.engine import checked, reloaded

    first, second = (jax.sharding.make_single_device_sharding(device) for device in jax.devices()[:2])
    served = {"kernel": jax.device_put(jnp.zeros((4, 8), jnp.bfloat16), first),
              "bias": jax.device_put(jnp.zeros((8,), jnp.float32), first)}
    trained = {"kernel": jax.device_put(jnp.arange(32, dtype=jnp.float32).reshape(4, 8) / 3, second),
               "bias": jax.device_put(jnp.ones((8,), jnp.float32), second)}
    formats = {"kernel": Format(Layout((0, 1)), first), "bias": None}
    owned = reloaded(checked(trained, served), served, formats=formats)
    kernel = owned["kernel"]
    assert kernel.sharding == first and kernel.dtype == jnp.bfloat16
    assert kernel.format.layout.major_to_minor == (0, 1)
    np.testing.assert_array_equal(kernel, trained["kernel"].astype(jnp.bfloat16))
    assert owned["bias"].sharding == first
    np.testing.assert_array_equal(owned["bias"], trained["bias"])
