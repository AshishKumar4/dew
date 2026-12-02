"""examples/serve_decisions.py: Jev's endpoint over Starlette, on Laya's toy checkpoint."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import jax
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from model_support import attending
from starlette.testclient import TestClient
from tool_support import load

from dew.checkpoints import Checkpoints
from dew.decision import Choice, Decide, Example
from dew.decision.calibration import Temperatures
from dew.decision.objective import DecisionObjective
from dew.inference import ScoringServer
from dew.training import Trainer

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "laya"
REQUEST = json.loads((FIXTURES / "cases.json").read_text())["quickstart"]


@pytest.fixture(scope="module")
def example():
    return load("serve_decisions", "examples")


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(FIXTURES / "tiny", param_dtype="float32")


@attending("xla")
def test_the_endpoint_answers_what_systemone_answers(example, decide):
    """`POST /v1/systemone` returns the task's own Jev response, field for field."""
    with TestClient(example.app(example.served(decide))) as client:
        response = client.post("/v1/systemone", json=REQUEST)
        assert response.status_code == 200
        assert response.json() == json.loads(json.dumps(decide.systemone(REQUEST)))
        assert client.get("/health").json() == {"model": decide.name}


@attending("xla")
@pytest.mark.parametrize("body", [
    b"{not json", b"[1, 2]",
    json.dumps({"questions": REQUEST["questions"]}).encode(),
    json.dumps({"state": "x", "questions": {"q": {"type": "rank", "instructions": "x"}}}).encode(),
])
def test_a_request_jev_would_refuse_gets_a_422_with_its_reason(example, decide, body):
    with TestClient(example.app(example.served(decide))) as client:
        response = client.post("/v1/systemone", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422 and response.json()["error"]


@attending("xla")
def test_an_api_key_is_required_once_set(example, decide):
    with TestClient(example.app(example.served(decide), api_key="secret")) as client:
        def status(key: str | None) -> int:
            headers = {} if key is None else {"authorization": f"Bearer {key}"}
            return client.post("/v1/systemone", json=REQUEST, headers=headers).status_code

        assert (status(None), status("wrong"), status("secret")) == (401, 401, 200)


@attending("xla")
def test_a_strict_endpoint_drops_the_images_jev_does_not_know(example, decide):
    body = {**REQUEST, "images": ["aGVsbG8="]}
    with TestClient(example.app(example.served(decide))) as client:
        assert client.post("/v1/systemone", json=body).status_code == 422
    with TestClient(example.app(example.served(decide, strict=True))) as client:
        strict = client.post("/v1/systemone", json=body)
    assert strict.status_code == 200 and strict.json() == json.loads(json.dumps(decide.systemone(REQUEST)))


class Counted:
    """`task` whose passes are counted, each by the rows it scores; its first pass waits until
    `expected` requests were admitted, so the rest wait in the queue meanwhile."""

    def __init__(self, task, expected: int):
        self.task, self.expected, self.calls = task, expected, []
        self.admitted, self.all_in = 0, threading.Event()

    def admit(self, request):
        scored = self.task.admit(request)
        self.admitted += 1
        if self.admitted == self.expected:
            self.all_in.set()
        return scored

    def planned(self):
        return self.task.planned()

    def forward(self, variables, rows):
        if not self.calls:
            self.all_in.wait()
        self.calls.append(len(rows))
        return self.task.forward(variables, rows)

    def compile(self, variables):
        return self.task.compile(variables)

    def answer(self, payload, outputs):
        return self.task.answer(payload, outputs)


@attending("xla")
def test_concurrent_requests_are_answered_together_each_with_its_own_response(example, decide):
    """Six requests posted at once, one of them a body Jev refuses: the refused one gets its own 422
    at admission, and the five's rows are answered in at most two passes, the first one's wait for
    them all holding the rest in the queue, each as it is alone in every field a batch cannot move
    (tests/test_decision_batches.py)."""
    from test_decision_batches import CASES, discrete

    bodies = [*CASES.values(), {"questions": REQUEST["questions"]}]
    task, variables = decide.scoring()
    counted = Counted(task, expected=len(bodies) - 1)
    together = threading.Barrier(len(bodies))
    with TestClient(example.app(ScoringServer.from_task(counted, variables))) as client:
        def post(body):
            together.wait()
            return client.post("/v1/systemone", json=body)

        with ThreadPoolExecutor(len(bodies)) as pool:
            responses = list(pool.map(post, bodies))
    assert counted.admitted == len(bodies) - 1 and len(counted.calls) <= 2 and max(counted.calls) >= 4
    for body, response in zip(bodies, responses, strict=True):
        if "state" not in body:
            assert response.status_code == 422 and response.json()["error"]
        else:
            assert response.status_code == 200
            assert discrete(response.json()) == discrete(json.loads(json.dumps(decide.systemone(body))))


@attending("xla")
def test_a_reload_under_concurrent_requests_pairs_each_answer_with_one_tasks_weights_and_calibration(
        example, decide):
    """A reload, while eight threads post requests one after another, swaps the task and its weights at
    once: every answer is exactly the lone answer of the task its response names, the old one's or
    the new one's, its weights with its own calibration, never one's weights with the other's
    calibration. One request a pass keeps each pass the lone answer's program. The reload comes once
    eight answers are back, so answers of both come."""
    from test_decision_batches import CASES

    old = replace(decide, name="v1")
    new = replace(decide, name="v2", calibration=replace(decide.calibration, temperatures=Temperatures(
        types={"choice": 3.0, "score": 3.0, "noul": 3.0})),
        variables=jax.tree.map(lambda leaf: leaf * 1.25 if np.issubdtype(leaf.dtype, np.floating) else leaf,
                               decide.variables))
    alone = {task.name: task for task in (old, new)}
    server = ScoringServer.from_task(*old.scoring(), rows=1)
    answered: list[tuple[dict, httpx.Response]] = []
    some = threading.Event()

    def poster(client, bodies):
        for body in bodies:
            answered.append((body, client.post("/v1/systemone", json=body)))
            if len(answered) >= 8:
                some.set()

    with TestClient(example.app(server)) as client, ThreadPoolExecutor(8) as pool:
        workers = [pool.submit(poster, client, list(CASES.values()) * 2) for _ in range(8)]
        assert some.wait(120), "eight answers did not come back"
        server.reload(*new.scoring())
        for worker in workers:
            worker.result()
    named = {response.json()["model"] for _, response in answered}
    assert named == {"v1", "v2"}
    for body, response in answered:
        assert response.status_code == 200
        assert response.json() == json.loads(json.dumps(alone[response.json()["model"]].systemone(body)))


@attending("xla")
def test_the_served_weights_are_restored_in_the_dtype_they_serve_in(example):
    """The endpoint restores a task's weights in the dtype it serves in unless told another, so a run
    trained in float32 takes the memory it is served in (ledger 1889): its leaves' dtypes are a
    bfloat16 load's, and a stated storage dtype holds."""
    import jax

    def dtypes(decide):
        return jax.tree.map(lambda leaf: leaf.dtype, decide.variables)

    tiny = str(FIXTURES / "tiny")
    served = example.loaded(example.Options(model=tiny, dtype="bfloat16"))
    narrow = Decide.from_pretrained(tiny, dtype="bfloat16", param_dtype="bfloat16")
    wide = Decide.from_pretrained(tiny, dtype="bfloat16", param_dtype="float32")
    assert dtypes(served) == dtypes(narrow) != dtypes(wide)
    stated = example.loaded(example.Options(model=tiny, dtype="bfloat16", param_dtype="float32"))
    assert dtypes(stated) == dtypes(wide)


@attending("xla")
def test_a_bfloat16_release_serves_in_its_stored_dtype_and_trains_a_step_on_float32_masters(tmp_path):
    """A release stored in bfloat16 (as GLiDE-9B's is) loads as a task in its stored dtype unless told
    another (`Decide.from_pretrained`'s `param_dtype`, as `dew.inference.pipeline`'s): its weights' dtypes
    a bfloat16 load's, its floating weights fewer resident bytes than a float32 load's of the same values,
    which holds each exactly widened; and a run from that float32 load steps float32 masters: one Adam step
    at a rate below the weights' bfloat16 resolution moves them where a bfloat16 weight rounds it away."""
    import jax.numpy as jnp

    Decide.from_pretrained(FIXTURES / "tiny", param_dtype="bfloat16").save_pretrained(tmp_path / "release")
    release = tmp_path / "release"
    served = Decide.from_pretrained(release, dtype="bfloat16")
    narrow = Decide.from_pretrained(release, dtype="bfloat16", param_dtype="bfloat16")
    wide = Decide.from_pretrained(release, dtype="bfloat16", param_dtype="float32")

    def floating(task):
        return [leaf for leaf in jax.tree.leaves(task.variables) if jnp.issubdtype(leaf.dtype, jnp.floating)]

    def resident(task):
        return sum(leaf.size * leaf.dtype.itemsize for leaf in floating(task))

    assert jax.tree.map(lambda leaf: leaf.dtype, served.variables) == jax.tree.map(
        lambda leaf: leaf.dtype, narrow.variables)
    assert resident(served) < resident(wide)
    for held, widened in zip(floating(served), floating(wide), strict=True):
        assert widened.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(held, np.float32), np.asarray(widened))

    asked = Example("the card was charged twice", {"q": Choice("Which team?", ["cards", "loans", "fraud"])},
                    {"q": "cards"})
    objective = DecisionObjective(wide)
    start = objective.init(jax.random.key(0))
    state = Trainer(objective, optax.adam(1e-5), key=0).fit(
        decision_rows([asked] * 8, 8, objective=objective.data()), steps=1, log_every=100)
    before, after = (jax.tree.leaves(tree["params"]) for tree in (start, state.variables))
    moved_below = 0
    for first, stepped in zip(before, after, strict=True):
        first, stepped = np.asarray(first), np.asarray(stepped)
        assert stepped.dtype == np.float32
        # Half a bfloat16 step at each nonzero weight, 2^(e - 8) of its binade e: an update narrower rounds
        # back to the weight in bfloat16.
        binade = np.floor(np.log2(np.abs(first), out=np.full(first.shape, -np.inf), where=first != 0))
        half = np.exp2(binade - 8)
        moved = np.abs(stepped - first)
        moved_below += int(np.sum((moved > 0) & (moved < half)))
    assert moved_below > 0


@attending("xla")
def test_a_saved_run_records_its_widths_and_a_server_of_it_compiles_its_passes_up_front(decide, tmp_path):
    """A fit records the most options a question its data holds, as its layout steps bound them
    (`Loader.widths`, `DecisionObjective.bind_widths`), with its checkpoint, over data that states none
    ahead; the task loaded from the run pads each pass's questions to them (`Budget`), so a scoring server
    over it compiles its passes' programs up front (ledger 2074). A record written before runs recorded
    them, or by one that recorded a count of questions beside them, loads with none, and its server
    compiles none ahead."""
    asked = Example("the card was charged twice", {"q": Choice("Which team?", ["cards", "loans", "fraud"])},
                    {"q": "cards"})
    laid = decide.layout.rows(decide.tokenizer, decide.specials, asked.state, asked.questions)
    options = max(len(question.options) for row in laid for question in row.questions)
    objective = DecisionObjective(decide)
    assert objective.options is None
    checkpoints = Checkpoints(str(tmp_path / "today"), keep=1)
    state = Trainer(objective, optax.sgd(0.0), key=0, checkpoints=checkpoints).fit(
        decision_rows([asked] * 8, 8, objective=objective.data()), steps=1, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    record = objective.inference_record()
    assert isinstance(record, dict) and record["options"] == options and "questions" not in record
    earlier = {**{name: value for name, value in record.items() if name != "options"}, "questions": 1}
    with Checkpoints(str(tmp_path / "earlier")) as written:
        written.save(1, state, artifact=earlier)
        written.wait()
    today, before = (Decide.from_run(str(tmp_path / name)) for name in ("today", "earlier"))
    # A pass's question slots are its windows' (`Decide.pass_shapes`): its options pad to the run's.
    assert today.budget.options == options and before.budget.options is None
    server = ScoringServer.from_task(*today.scoring())
    assert server.programs and server.programs == today.pass_shapes
    assert not ScoringServer.from_task(*before.scoring()).programs


@attending("xla")
def test_a_scoring_server_compiles_its_passes_up_front_and_none_while_it_serves(decide):
    """A scoring server (`ScoringServer.from_task`) over a task whose budget declares the questions and
    options a pass pads to (`Budget`), the run's widest, compiles every pass's program up front, a few
    shapes the task declares once (`Decide.pass_shapes`): a few row counts at each of the layout's
    lengths. Then requests of every length, question and option count, alone and together, compile no
    forward while it serves; a server that compiled none up front compiles them as they come, which
    the same count shows (ledger 2033), as JAX's compile events name the forward's program (`Compiles`,
    A31: not its log's wording)."""
    from test_decision_batches import CASES

    from dew.decision.task import Budget
    from dew.telemetry.compiles import Compiles

    bodies = [*CASES.values(), {**REQUEST, "state": REQUEST["state"] * 6}]
    single = {**REQUEST, "questions": dict(list(REQUEST["questions"].items())[:1])}

    def compiled_while_serving(server: ScoringServer) -> list[str]:
        # The forward's own programs (`Decide._forward`, jitted as logits); a host-side pad is not one.
        with Compiles("logits") as compiles:
            for batch in (bodies, [single]):
                futures = [server.submit(body) for body in batch]
                server.run()
                for future in futures:
                    future.result()
        return [program.where for program in compiles.programs if program.kind == "compiled"]

    # A width of its own, so the cold server compiles programs the declared one has not.
    cold = replace(decide, budget=Budget(options=24))
    assert compiled_while_serving(ScoringServer(*cold.scoring(), rows=64))
    declared = replace(decide, budget=Budget(options=16))
    server = ScoringServer.from_task(*declared.scoring())
    assert server.programs == declared.pass_shapes
    assert len(set(server.programs)) == len(server.programs) <= 16
    assert not compiled_while_serving(server)


def test_a_server_handed_the_programs_an_earlier_one_kept_compiles_none_and_answers_the_same(tmp_path):
    """A scoring server started with the programs an earlier process of its task kept
    (`dew.training.ahead.keeping`, its `ScoringServer.from_task` within `kept`) traces and lowers each
    pass's program and runs the kept executable of the program it lowers to: in a fresh process with no
    persistent cache it compiles no forward, before its first pass or while it serves, and answers each
    request exactly as the server that compiled them did. Every program the first server compiled up front
    is kept, none refused."""
    import process_support

    worker = Path(__file__).with_name("kept_scoring_worker.py")
    path = str(tmp_path / "scoring.dew-aot")
    kept = process_support.fresh(worker, "keep", path)
    assert kept["refused"] == [] and kept["kept"] == kept["programs"] > 1
    taken = process_support.fresh(worker, "take", path, variables={"JAX_ENABLE_COMPILATION_CACHE": "false"})
    assert taken["compiled"] == [] and taken["programs"] == kept["programs"]
    assert taken["responses"] == kept["responses"]


@attending("xla")
def test_a_budget_names_the_lengths_and_window_counts_its_passes_compile(decide):
    """A budget names the shapes a server compiles (`Budget.lengths`, `Budget.counts`): by default the
    layout's window and three halvings, each at one window, the powers of 8 and the most its tokens and
    rows allow; one length at the most windows alone compiles one program, which serves requests of every
    length, question and option count, alone and together, compiling nothing more."""
    from test_decision_batches import CASES

    from dew.decision.task import Budget
    from dew.telemetry.compiles import Compiles

    window = decide.layout.max_len
    default = replace(decide, budget=Budget(options=16))
    shortest = len(default._probe[0].tokens)
    lengths = {max(shortest, window >> step) for step in range(4)}
    assert {shape.length for shape in default.pass_shapes} == lengths
    most = {shape.length: shape.rows for shape in default.pass_shapes}
    for length in most:
        counts = sorted(shape.rows for shape in default.pass_shapes if shape.length == length)
        powers = [8 ** power for power in range(len(counts)) if 8 ** power < most[length]]
        assert counts == sorted({*powers, most[length]})
    lone = replace(decide, budget=Budget(options=16, lengths=1, counts=(1, "most")))
    assert [(shape.length, shape.rows) for shape in lone.pass_shapes] == [(window, 1), (window, most[window])]
    one = replace(decide, budget=Budget(options=16, lengths=1, counts=("most",)))
    server = ScoringServer.from_task(*one.scoring())
    assert server.programs == one.pass_shapes
    assert [(shape.length, shape.rows) for shape in one.pass_shapes] == [(window, most[window])]
    with Compiles("logits") as compiles:
        futures = [server.submit(body) for body in [*CASES.values(), REQUEST]]
        server.run()
        for future in futures:
            future.result()
    assert [program for program in compiles.programs if program.kind == "compiled"] == []
    alone = replace(decide, budget=Budget(options=16, counts=(1, 10 ** 6)))
    assert {shape.rows for shape in alone.pass_shapes} <= {1, *most.values()}
    for refused in ({"lengths": 0}, {"counts": ()}, {"counts": (0,)}, {"counts": ("some",)}):
        with pytest.raises(ValueError):
            Budget(**refused)


@attending("xla")
def test_a_call_over_known_rows_compiles_the_shapes_its_passes_take_alone(decide):
    """A call over rows it holds (`Decide.logits`) compiles the programs its passes take and none other: a
    few short requests take one of the budget's shapes; compiled first over those rows
    (`compile_scoring(rows=...)`, the shapes `planned_shapes` gives), all at once, that one alone
    compiles, and the call then compiles nothing."""
    from dew.decision import Question
    from dew.decision.task import Budget
    from dew.telemetry.compiles import Compiles

    single = {**REQUEST, "questions": dict(list(REQUEST["questions"].items())[:1])}
    questions = {name: Question.from_wire(wire) for name, wire in single["questions"].items()}

    def compiled(run) -> int:
        with Compiles("logits") as compiles:
            run()
        return len([program for program in compiles.programs if program.kind == "compiled"])

    lazy = replace(decide, budget=Budget(options=24))
    rows = [row for _ in range(3) for row in lazy._encoded(single["state"], questions)]
    planned = lazy.planned_shapes(rows)
    assert len(planned) == 1 and len(lazy.pass_shapes) > 1
    assert compiled(lambda: lazy.logits(rows)) == len(planned)
    ahead = replace(decide, budget=Budget(options=20))
    assert compiled(lambda: ahead.compile_scoring(rows=rows)) == len(planned)
    assert compiled(lambda: ahead.logits(rows)) == 0


@attending("xla")
def test_a_call_over_requests_scores_in_a_servers_passes_over_its_programs(decide):
    """`Decide`'s call over requests scores them in the passes a scoring server runs (`RowScoring`, one
    path for a call and a server, ledger 2514): over a task whose budget declares its widths, after its
    passes' programs compile up front (`compile_scoring`), requests of every length, question and option
    count compile no forward, and each is answered as its lone call answers it, in the fields a padded
    pass cannot move."""
    from test_decision_batches import CASES

    from dew.decision import Question
    from dew.decision.task import Budget
    from dew.telemetry.compiles import Compiles

    declared = replace(decide, budget=Budget(options=16))
    declared.compile_scoring()
    requests = [(body["state"], {name: Question.from_wire(wire) for name, wire in body["questions"].items()})
                for body in [*CASES.values(), REQUEST]]
    with Compiles("logits") as compiles:
        together = declared(requests)
    compiled = [program.where for program in compiles.programs if program.kind == "compiled"]
    assert not compiled, compiled
    def discrete(answers) -> dict:
        # The fields a padded pass cannot move (tests/test_decision_batches.py's `DISCRETE`).
        return {name: (answer.kind, int(np.argmax(answer.probabilities)), answer.abstained)
                for name, answer in answers.items()}

    for (state, questions), answers in zip(requests, together, strict=True):
        assert discrete(answers) == discrete(declared(state, questions))


@attending("xla")
def test_a_tasks_later_calls_trace_and_compile_nothing(decide):
    """A task's later call of a request its first one shaped traces no program and compiles none
    (`Compiles`), its call's server included, and answers as the first did."""
    from dew.decision import Question
    from dew.telemetry.compiles import Compiles

    questions = {name: Question.from_wire(wire) for name, wire in REQUEST["questions"].items()}
    first = decide(REQUEST["state"], questions)
    for _ in range(2):
        with Compiles(None) as compiles:
            again = decide(REQUEST["state"], questions)
        assert compiles.programs == [], [program.name for program in compiles.programs]
        for name, answer in again.items():
            np.testing.assert_array_equal(answer.probabilities, first[name].probabilities)


@attending("xla")
def test_a_scoring_pass_looks_at_every_waiting_request(decide):
    """A pass takes rows from every waiting request while its plan takes them, not from a bounded few: a
    hundred short requests one pass's windows hold are answered in one step, where a pass of 64 requests
    at most left the rest to a second, its windows part empty (ledger 2514). Its windows at one count a
    length, the most, so no pass leaves rows to a smaller count's (`PassPlan.taken`)."""
    from dew.decision import Question

    decide = replace(decide, budget=replace(decide.budget, counts=("most",)))
    single = {**REQUEST, "questions": dict(list(REQUEST["questions"].items())[:1])}
    questions = {name: Question.from_wire(wire) for name, wire in single["questions"].items()}
    plan = decide.planned()
    assert all(plan.add(row) for _ in range(100) for row in decide._encoded(single["state"], questions))
    server = ScoringServer(*decide.scoring())
    futures = [server.submit(single) for _ in range(100)]
    server.step()
    assert all(future.done() for future in futures)


@attending("xla")
def test_a_reload_after_a_cancelled_request_plans_the_next_pass_with_the_new_task(decide):
    """A request cancelled while it waits leaves the queue as its pass is chosen, and with it any plan of its
    row, so the request after it, laid out by the task a reload put in place, is planned by that task: a
    pass the old task's windows would hold, but not the new one's, splits into passes the new one holds."""
    from dew.decision.task import Budget

    wide = replace(decide, budget=Budget(rows=8))
    server = ScoringServer(*wide.scoring(), rows=64)
    dropped = server.submit(REQUEST)
    assert dropped.cancel()
    narrow = replace(decide, budget=Budget(rows=1))
    task, variables = narrow.scoring()
    server.reload(task, variables)
    # A short state, so the old task's windows would hold several of its rows.
    many = {**REQUEST, "state": "Hi.", "questions": {f"{name}{copy}": question for copy in range(3)
                                                     for name, question in REQUEST["questions"].items()}}
    answered = server.submit(many)
    server.run()
    alone = narrow.systemone(many)
    assert answered.result() == alone


@attending("xla")
def test_a_scoring_server_reports_the_share_of_each_pass_shapes_tokens_its_rows_held(decide):
    """A served task counts, per pass shape, the tokens its passes computed, `rows` windows of `length`
    tokens each, and the real tokens of the rows they scored (`PassTokens`, row 2772): the share of each
    shape's, and of every pass's, reads what padding costs the server, which reports it with the requests
    its task admitted (`ScoringServer.metrics`, rows 2772 and 3362)."""
    from test_decision_batches import CASES

    task, variables = decide.scoring()
    server = ScoringServer.from_task(task, variables)
    futures = [server.submit(body) for body in CASES.values()]
    server.run()
    for future in futures:
        future.result()
    # The rows each request lays out, by a task of its own: admitting them again on the served task would
    # count them again.
    laid, _ = decide.scoring()
    held = [row for body in CASES.values() for row in laid.admit(body).rows if row.media is None]
    shapes = task.passes.shapes
    assert shapes and sum(passes.real for passes in shapes.values()) == sum(
        len(row.encoded.tokens) for row in held)
    assert set(shapes) <= set(decide.pass_shapes)
    # Each pass computes its shape's windows, or more where a mesh's devices pad them (`RowPlan.count`).
    assert all(passes.windows >= passes.passes * shape.rows for shape, passes in shapes.items())
    computed = sum(passes.windows * shape.length for shape, passes in shapes.items())
    metrics = server.metrics()
    # The server reports the task's passes and what it admitted and refused (`WireScoring.metrics`).
    assert metrics == {**task.passes.metrics(), **task.counts.metrics("served")}
    assert metrics["data/rows/served"] == task.counts.accepted == len(CASES)
    assert metrics["served/real_token_share"] == sum(passes.real for passes in shapes.values()) / computed
    assert 0 < metrics["served/real_token_share"] < 1
    assert {name for name in metrics if name.endswith("/passes")} == {
        f"served/passes/{shape.rows}x{shape.length}/passes" for shape in shapes}


@attending("xla")
def test_a_pass_that_overruns_a_window_count_runs_the_rest_in_a_pass_of_its_own(decide):
    """A server's pass whose rows fill every window of a declared count (`Decide.pass_shapes`: 1, 8, 64 and
    the most, a length's) and take one past it runs the rows in that count's windows and leaves the rest
    to a pass of its own shape (`PassPlan.taken`), computing fewer tokens than the next count's whole pass:
    a server's last pass of 512 requests held 29% of its 32 windows' tokens, a fifth of every pass's tokens
    padding (row 3330). Every request is answered as it is alone in every field a batch cannot move."""
    import itertools

    from test_decision_batches import CASES, discrete

    laid, _ = decide.scoring()
    plan, bodies = decide.planned(), []
    # Requests until their rows fill a declared count's windows and take one past them.
    for body in itertools.islice(itertools.cycle(CASES.values()), 4096):
        assert all(plan.add(row.encoded) for row in laid.admit(body).rows)
        bodies.append(body)
        whole = plan.shape()
        counts = {shape.rows for shape in decide.pass_shapes if shape.length == whole.length}
        if max(plan.windows()) in counts - {1} and max(plan.windows()) + 1 < whole.rows:
            break
    task, variables = decide.scoring()
    server = ScoringServer.from_task(task, variables)
    futures = [server.submit(body) for body in bodies]
    server.run()
    shapes = task.passes.shapes
    computed = sum(passes.windows * shape.length for shape, passes in shapes.items())
    assert sum(passes.passes for passes in shapes.values()) == 2 and computed < whole.rows * whole.length
    lone = {id(body): discrete(json.loads(json.dumps(decide.systemone(body)))) for body in CASES.values()}
    assert all(discrete(future.result()) == lone[id(body)]
               for body, future in zip(bodies, futures, strict=True))

