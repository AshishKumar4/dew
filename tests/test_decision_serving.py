"""examples/serve_decisions.py: Jev's endpoint over Starlette, on Laya's toy checkpoint."""

import json
import threading
from pathlib import Path

import jax
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from model_support import attending
from tool_support import load

from dew.checkpoints import Checkpoints
from dew.decision import Choice, Decide, Example
from dew.decision.objective import DecisionObjective
from dew.decision.task import PassShape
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
def test_a_bfloat16_release_serves_in_its_stored_dtype_and_trains_a_step_on_float32_masters(tmp_path):
    """A release stored in bfloat16 (as GLiDE-9B's is) loads as a task in its stored dtype unless told
    another (`Decide.from_pretrained`'s `param_dtype`, as `dew.inference.pipeline`'s): its weights' dtypes
    a bfloat16 load's, its floating weights fewer resident bytes than a float32 load's of the same values,
    which holds each exactly widened; and a run from that float32 load steps float32 masters: one Adam step
    at a rate below the weights' bfloat16 resolution moves weights a bfloat16 weight's rounding keeps."""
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
    lost = 0
    for first, stepped in zip(before, after, strict=True):
        first, stepped = np.asarray(first), np.asarray(stepped)
        assert stepped.dtype == np.float32
        # A weight the step moved whose move a bfloat16 weight rounds away: rounded to bfloat16, the stepped
        # master is the weight it started from (each a bfloat16 value, the release's).
        lost += int(np.sum((stepped != first) & (stepped.astype(jnp.bfloat16) == first.astype(jnp.bfloat16))))
    assert lost > 0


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
    server = ScoringServer.from_task(*today.scoring(), ahead=True)
    assert server.programs and server.programs == today.pass_shapes
    assert not ScoringServer.from_task(*before.scoring(), ahead=True).programs


@attending("xla")
def test_a_release_stating_no_sharing_serves_its_questions_over_one_copy_of_its_state(tmp_path):
    """A release whose layout states no sharing, over a backbone and head that read each question as its own
    row (a tiny Qwen3.5's letter readout), serves a request's questions over one copy of its state
    (`Decide.of`, `shared_for`): the rows a task built in code lays, answered bit for bit as a release
    stating that sharing; saved and loaded again it states no sharing still, the sharing derived again by
    each reader, not pinned at the server's window; one that states a question a row keeps it (row 15393)."""
    from dataclasses import replace

    from real_tokenizers import backbone_reading, real_tokenizer

    from dew.decision.head import LabelReadout
    from dew.decision.layout import Labels, Specials, default_layout
    from dew.decision.model import DecisionModel
    from dew.decision.sources import PretrainedDecision
    from dew.interop.pretrained import Pretrained

    tokenizer = real_tokenizer("gpt2")
    source = Pretrained.load(backbone_reading("gpt2", tmp_path / "backbone"), dtype="float32")
    width, dtype = DecisionModel.head_size(source.model)
    layout = replace(default_layout(causal=True, one_question=True), labels=Labels(), max_len=256)
    objective = DecisionObjective(source, tokenizer=tokenizer, specials=Specials.of(tokenizer), layout=layout,
                                  head=LabelReadout(features=width, label_ids=(), dtype=dtype, count=3))
    built = Decide(objective.model, objective.init(jax.random.key(0)), objective.stated, objective.tokenizer,
                   objective.specials)
    questions = {name: Choice(f"Which {name}?", ["billing", "technical", "sales"])
                 for name in ("team", "queue", "owner")}
    request = [("we were billed twice and the site is down", questions)]
    unstated = PretrainedDecision.of(built)
    stating = replace(unstated, layout=built.layout)
    served = Decide.of(unstated)
    assert served.rows(request) == built.rows(request)
    [[shared]] = served.rows(request)
    assert len(shared.questions) == len(questions)
    answers, stated = served(*request[0]), Decide.of(stating)(*request[0])
    for name in questions:
        np.testing.assert_array_equal(answers[name].probabilities, stated[name].probabilities)
    served.save_pretrained(tmp_path / "release")
    reloaded = Decide.from_pretrained(tmp_path / "release")
    assert reloaded.declared == objective.stated and reloaded.rows(request) == built.rows(request)
    apart = Decide.of(replace(unstated, layout=replace(objective.stated, shared_state=1)))
    assert [len(row.questions) for row in apart.rows(request)[0]] == [1] * len(questions)


@attending("xla")
def test_a_server_of_a_known_workload_compiles_the_shapes_its_passes_take_alone(decide):
    """A scoring server of a known offline workload, its bodies submitted whole, compiles the programs of the
    shapes its passes take as its own steps would take them (`ScoringServer.compile_waiting`), none of the
    rest of the default ladder, which a server of unknown traffic compiles whole (`pass_shapes`), and none
    behind its steps though built as that server is (`from_task`); it answers each body as that server does
    (row 15396). The task's pass of those rows alone (`Decide.compile_passes`, before a plan placed it) is
    the program the pass its plan places runs, which then compiles nothing (row 15905)."""
    from dataclasses import replace

    from dew.decision import Question
    from dew.telemetry.compiles import Compiles

    bodies = [REQUEST, {**REQUEST, "state": "Is the site down?"}]
    asked = [(body["state"], {name: Question.from_wire(wire) for name, wire in body["questions"].items()})
             for body in bodies]
    options = max(len(question.options) for _, questions in asked for question in questions.values())
    task = replace(decide, budget=replace(decide.budget, options=options))
    online = ScoringServer.from_task(*task.scoring(), ahead=True)
    known = ScoringServer.from_task(*task.scoring())
    futures = [[server.submit(body) for body in bodies] for server in (online, known)]
    known.compile_waiting()
    assert known.programs and set(known.programs) < set(online.programs)
    rows = [row for laid in task.rows(asked) for row in laid]
    task.compile_passes(None, [rows])
    with Compiles(None) as compiles:
        for server in (online, known):
            server.run()
        task._pass(task._planned(rows))
    assert compiles.count == 0, compiles.programs
    for each, again in zip(*futures, strict=True):
        assert each.result() == again.result()


@attending("xla")
def test_a_server_whose_rows_overrun_its_pass_answers_them_in_passes_it_warmed(decide):
    """One window per pass, all windows together and splitting a planned pass after admission
    give the same answers in the same order without a compile on the first live pass."""
    from dataclasses import replace

    from dew.decision import Question
    from dew.nn.kernels.options import keeping, release
    from dew.telemetry.compiles import Compiles
    from dew.telemetry.instrumentation import compiled_memory
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import admission, least_limit

    task = replace(decide, budget=replace(decide.budget, lengths=1, counts=(1, 16), rows=16))
    (length,) = {shape.length for shape in task.pass_shapes}
    first = next(iter(REQUEST["questions"]))
    bodies = [{"state": f"Ticket {index}: is the site down?",
               "questions": {first: REQUEST["questions"][first]}} for index in range(16)]
    asked = {first: Question.from_wire(bodies[0]["questions"][first])}
    rows = [row for group in task.rows([(body["state"], asked) for body in bodies]) for row in group]
    assert all(length // 2 < len(row.tokens) <= length for row in rows)
    release()
    jax.clear_caches()
    narrow = ScoringServer(*replace(task, budget=replace(task.budget, rows=1)).scoring())
    futures = [narrow.submit(body) for body in bodies]
    peaks = []

    def measured(program, lowered, executable):
        charged = compiled_memory(executable)
        if charged is not None:
            peaks.append(least_limit(jax.devices()[0], [admission(charged)]))

    with keeping(measured):
        narrow.compile_waiting()
    with Compiles(None) as compiles:
        narrow.run()
    assert not compiles.count, compiles.programs
    passes = sum(value for name, value in narrow.metrics().items() if name.endswith("/passes"))
    assert passes == len(bodies), narrow.metrics()
    whole = ScoringServer(*task.scoring())
    again = [whole.submit(body) for body in bodies]
    small = max(peaks)
    peaks.clear()
    with keeping(measured):
        whole.run()
    assert [future.result() for future in futures] == [future.result() for future in again]
    # A device with room for the small executable must split at existing windows.
    limited = ScoringServer(*task.scoring())
    with stand_in_gpus(jax.devices(), (small + max(peaks)) // 2, share=1):
        split = [limited.submit(body) for body in bodies]
        limited.compile_waiting()
        with Compiles(None) as warm:
            limited.run()
    assert warm.count == 0 and limited.metrics() == narrow.metrics()
    assert [future.result() for future in futures] == [future.result() for future in split]

    # The first live answer remains usable if the allocator cannot hold the remaining
    # programs. Lazy warming must report the same refusal as warming the declared ladder.
    stated = replace(task, budget=replace(task.budget, options=4))
    lazy = ScoringServer.from_task(*stated.scoring())
    initial = lazy.submit(bodies[0])
    with stand_in_gpus(jax.devices(), small * 2, share=1):
        lazy.step()
    final = lazy.submit(bodies[0])
    with stand_in_gpus(jax.devices(), 1, share=1):
        with pytest.raises(MemoryError):
            ScoringServer.from_task(*stated.scoring(), ahead=True)
        with pytest.raises(MemoryError):
            lazy.run()
    assert initial.result() == final.result() == futures[0].result()


@attending("xla")
@pytest.mark.parametrize("rows", [None, 1])
def test_a_server_of_a_known_workload_compiles_every_program_its_passes_run_whatever_its_budget(decide, rows):
    """A scoring server of a known offline workload compiles each program its passes run as its own steps
    take them (`ScoringServer.compile_waiting`, one planner of a pass), so serving them compiles nothing:
    over a budget declaring no options, a release's default, each pass's own width (its rows' widest,
    rounded up to a power of two) (row 15411), and under a server's bound on the requests a step looks at
    (`rows`), the passes that bound makes, which a warm-up planning the workload apart from the server's
    steps did not compile (the 06:00 audit's #9). Two bodies of four and two options: one pass and one
    program of four unbounded, a pass each of its own width bounded to one request, each warmed by its
    own width. Every executable an earlier test compiled is released first, so none of them serves a pass
    the warm-up left out."""
    from dataclasses import replace

    from dew.nn.kernels.options import release
    from dew.telemetry.compiles import Compiles

    billing = {"type": "choice", "instructions": "Is this about billing?",
               "criteria": {"yes": "a charge or a refund", "no": "anything else"}}
    bodies = [REQUEST, {"state": "Is the site down?", "questions": {"billing": billing}}]
    task = replace(decide, budget=replace(decide.budget, options=None))
    release()
    jax.clear_caches()
    known = ScoringServer(*task.scoring(), rows=rows)
    futures = [known.submit(body) for body in bodies]
    known.compile_waiting()
    widths = [program.options for program in known.programs if isinstance(program, PassShape)]
    assert len(widths) == len(known.programs) and sorted(widths) == ([4] if rows is None else [2, 4])
    with Compiles(None) as compiles:
        known.run()
    assert [program.name for program in compiles.programs if program.kind == "compiled"] == []
    assert all(future.result() for future in futures)


@attending("xla")
def test_a_row_its_pass_refuses_leaves_the_rows_it_took_to_run_as_placed(decide):
    """Two bodies of one row filling a window each, over a budget of one window: the plan takes the first and
    refuses the second (`PassPlan.add`), still holding the first as it placed it, so a warm-up and a server's
    steps run it in a pass of its own and the second in the next, each body answered as a server of it alone
    answers it (row 15824)."""
    from dataclasses import replace

    from dew.decision import Question

    task = replace(decide, budget=replace(decide.budget, lengths=1, counts=(1,)))
    (length,) = {shape.length for shape in task.pass_shapes}
    first = next(iter(REQUEST["questions"]))
    bodies = [{"state": state, "questions": {first: REQUEST["questions"][first]}}
              for state in ("Is the site down?", "We were billed twice.")]
    for body in bodies:
        asked = {name: Question.from_wire(wire) for name, wire in body["questions"].items()}
        [row] = task.rows([(body["state"], asked)])[0]
        # A window holds one such row alone.
        assert length // 2 < len(row.tokens) <= length, (len(row.tokens), length)
    (warm, variables), (stepping, again) = task.scoring(), task.scoring()
    warmed, stepped = ScoringServer(warm, variables), ScoringServer(stepping, again)
    futures = [[server.submit(body) for body in bodies] for server in (warmed, stepped)]
    warmed.compile_waiting()
    for server in (warmed, stepped):
        server.run()
    assert warm.passes.shapes[(1, length)].passes == stepping.passes.shapes[(1, length)].passes == 2
    alone = [ScoringServer(*task.scoring()) for _ in bodies]
    answers = [each.submit(body) for each, body in zip(alone, bodies, strict=True)]
    for each in alone:
        each.run()
    expected = [answer.result() for answer in answers]
    assert [[future.result() for future in each] for each in futures] == [expected, expected]


@attending("xla")
def test_a_pass_its_plan_cuts_short_runs_its_first_rows_at_their_narrower_shape_as_placed(decide):
    """Three bodies of one row a window each, over a budget of one, two or eight windows: the three would
    take a pass of eight, so the plan runs the first two in a pass of two and the last after in a pass of its
    own (`PassPlan.taken`, row 3330), each pass placed once and run and warmed as placed (`PlannedPass`, row
    15824): the server's passes are those two shapes, a warm-up compiles each program its passes run so
    serving compiles nothing, and each body is answered as a server of it alone answers it. A plan of the
    three asked for the pass of its first two before how many it takes (`PassPlan.final`, then `taken`)
    places them at that narrower shape all the same."""
    from dataclasses import replace

    from dew.decision import Question
    from dew.decision.task import PassPlan
    from dew.telemetry.compiles import Compiles

    task = replace(decide, budget=replace(decide.budget, lengths=1, counts=(1, 2, 8)))
    (length,) = {shape.length for shape in task.pass_shapes}
    first = next(iter(REQUEST["questions"]))
    bodies = [{"state": state, "questions": {first: REQUEST["questions"][first]}}
              for state in ("Is the site down?", "We were billed twice.", "Cancel my plan.")]
    rows = []
    for body in bodies:
        asked = {name: Question.from_wire(wire) for name, wire in body["questions"].items()}
        [row] = task.rows([(body["state"], asked)])[0]
        # A window holds one such row alone.
        assert length // 2 < len(row.tokens) <= length, (len(row.tokens), length)
        rows.append(row)
    plan = PassPlan.holding(task, rows)
    cut = plan.final(rows[:2])
    assert (cut.shape.rows, cut.shape.length, plan.taken()) == (2, length, 2), cut.shape
    scored, variables = task.scoring()
    server = ScoringServer(scored, variables)
    futures = [server.submit(body) for body in bodies]
    server.compile_waiting()
    with Compiles(None) as compiles:
        server.run()
    assert [program.name for program in compiles.programs if program.kind == "compiled"] == []
    assert set(scored.passes.shapes) == {(2, length), (1, length)}, scored.passes.shapes
    alone = [ScoringServer(*task.scoring()) for _ in bodies]
    answers = [each.submit(body) for each, body in zip(alone, bodies, strict=True)]
    for each in alone:
        each.run()
    assert [future.result() for future in futures] == [answer.result() for answer in answers]
