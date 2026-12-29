"""examples/serve_decisions.py: Jev's endpoint over Starlette, on Laya's toy checkpoint."""

import functools
import gc
import importlib.util
import json
import operator
import sys
import weakref
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from model_support import attending
from reference_error import as_given, assert_as_exact, assert_rows_near, dew_path
from test_decision_packing import LABELS, SEVERITY, SPECIALS, TEAM, TOKENIZER, URGENT

from dew.checkpoints import Checkpoints
from dew.decision import Choice, ConfidenceExit, Decide, Example
from dew.decision.head import LabelReadout
from dew.decision.layout import AnswerCue, Instructions, OptionLines, SegmentLayout, State, Text, Values
from dew.decision.objective import DecisionObjective
from dew.decision.task import Budget, PassShape
from dew.inference import ScoringServer
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.telemetry.compiles import Compiles
from dew.training import Trainer

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "laya"
REQUEST = json.loads((FIXTURES / "cases.json").read_text())["quickstart"]


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(FIXTURES / "tiny", param_dtype="float32")


def full_window_requests(task, states):
    from dew.decision import Question

    (length,) = {shape.length for shape in task.pass_shapes}
    name = next(iter(REQUEST["questions"]))
    question = REQUEST["questions"][name]
    bodies = [{"state": state, "questions": {name: question}} for state in states]
    rows = [row for row, in task.rows([(state, {name: Question.from_wire(question)}) for state in states])]
    assert all(length // 2 < len(row.tokens) <= length for row in rows)
    return length, bodies, rows


def served_alone(task, bodies):
    answers = []
    for body in bodies:
        server = ScoringServer(*task.scoring())
        future = server.submit(body)
        server.run()
        answers.append(future.result())
    return answers


class HostTokens(tuple):
    """A request's tokens that record each time a scoring pass materializes them on the host."""

    reads = 0

    def __array__(self, dtype=None, copy=None):
        self.reads += 1
        return np.fromiter(self, dtype=dtype, count=len(self))


@attending("xla")
def test_a_bfloat16_release_serves_in_its_stored_dtype_and_trains_a_step_on_float32_masters(tmp_path):
    """A release stored in bfloat16 (as GLiDE-9B's is) loads as a task in its stored dtype unless told
    another (`Decide.from_pretrained`'s `param_dtype`, as `dew.inference.pipeline`'s): its weights' dtypes
    a bfloat16 load's, its floating weights fewer resident bytes than a float32 load's of the same values,
    which holds each exactly widened; and a run from that float32 load steps float32 masters: one Adam step
    at a rate below the weights' bfloat16 resolution moves weights a bfloat16 weight's rounding keeps."""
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
    laid = wide.layout.rows(wide.tokenizer, wide.specials, asked.state, asked.questions)
    options = max(len(question.options) for row in laid for question in row.questions)
    objective = DecisionObjective(wide)
    assert objective.options is None
    start = objective.init(jax.random.key(0))
    with Checkpoints(str(tmp_path / "today"), keep=1) as checkpoints:
        state = Trainer(objective, optax.adam(1e-5), key=0, checkpoints=checkpoints).fit(
            decision_rows([asked] * 8, 8, objective=objective.data()), steps=1, checkpoint_every=1,
            log_every=100)
        checkpoints.wait()
    before, after = (jax.tree.leaves(tree["params"]) for tree in (start, state.variables))
    lost = 0
    for first, stepped in zip(before, after, strict=True):
        first, stepped = np.asarray(first), np.asarray(stepped)
        assert stepped.dtype == np.float32
        # A weight the step moved whose move a bfloat16 weight rounds away: rounded to bfloat16, the stepped
        # master is the weight it started from (each a bfloat16 value, the release's).
        lost += int(np.sum((stepped != first) & (stepped.astype(jnp.bfloat16) == first.astype(jnp.bfloat16))))
    assert lost > 0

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
    each reader, not pinned at the server's window; one that states a question a row keeps it (row 15393).
    The layout stating four questions over one state, over a head reading one question a row, is refused,
    where it was read a question a row (row 19674)."""
    from dataclasses import replace

    from real_tokenizers import backbone_reading, real_tokenizer

    from dew.decision.head import DecisionHead, LabelReadout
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
    stated = replace(layout, labels=None, shared_state=4)
    with pytest.raises(ValueError):
        DecisionObjective(source, tokenizer=tokenizer, specials=Specials.of(tokenizer), layout=stated,
                          head=DecisionHead(width, dtype=dtype))
    given = replace(objective.layout, shared_state=None)
    built = Decide(objective.model, objective.init(jax.random.key(0)), given, objective.tokenizer,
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
    assert reloaded.declared == given and reloaded.rows(request) == built.rows(request)
    apart = Decide.of(replace(unstated, layout=replace(given, shared_state=1)))
    assert [len(row.questions) for row in apart.rows(request)[0]] == [1] * len(questions)


@attending("xla")
def test_a_server_of_a_known_workload_compiles_the_shapes_its_passes_take_alone(decide):
    """A scoring server of a known offline workload, its bodies submitted whole, compiles the programs of the
    shapes its passes take as its own steps would take them (`ScoringServer.compile_waiting`), none of the
    rest of the default ladder, which a server of unknown traffic compiles whole (`pass_shapes`), and none
    behind its steps though built as that server is (`from_task`); it answers each body as that server does
    (row 15396). The task's pass of those rows alone (`Decide.compile_passes`, before a plan placed it) is
    the program the pass its plan places runs, which then compiles nothing (row 15905)."""
    from dew.decision import Question
    from dew.nn.kernels.options import release
    from dew.training.ahead import stand_in_gpus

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
    scored, variables = task.scoring()
    admitted = [row for body in bodies for row in scored.admit(body).rows]
    tokens = [HostTokens(row.encoded.tokens) for row in admitted]
    wire = [replace(row, encoded=replace(row.encoded, tokens=ids))
            for row, ids in zip(admitted, tokens, strict=True)]
    with stand_in_gpus(jax.devices(), 8 * 2**30, share=1):
        for expected_reads in (1, 2):
            assert scored.compile_passes(variables, [wire]) == known.programs
            assert all(ids.reads == expected_reads for ids in tokens)
            if expected_reads == 1:
                release()  # A remembered width must still warm its evicted executable on the next call.
    rows = [row for group in task.rows(asked) for row in group]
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
    give the same answers in the same order without a compile on the first live pass. A device with room
    between one window's pass and all of them holds the windows its whole pass's compile reads room for,
    past the declared counts: fewer passes than one window each. What its whole pass's compile was refused
    is held no more, by the program or its device."""
    from dew.nn.kernels.options import keeping, release
    from dew.telemetry.instrumentation import compiled_memory
    from dew.telemetry.room import admission
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import least_limit

    task = replace(decide, budget=replace(decide.budget, lengths=1, counts=(1, 16), rows=16))
    _, bodies, _ = full_window_requests(task, [f"Ticket {i}: is the site down?" for i in range(16)])
    release()
    jax.clear_caches()
    narrow = ScoringServer(*replace(task, budget=replace(task.budget, rows=1)).scoring())
    futures = [narrow.submit(body) for body in bodies]
    peaks, compiled = [], []

    def measured(program, lowered, executable):
        charged = compiled_memory(executable)
        if charged is not None:
            peaks.append(least_limit(jax.devices()[0], [admission(charged)]))
            compiled.append((peaks[-1], weakref.ref(executable)))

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
    # A device with room for the small executable splits at existing windows, as many a pass as it holds.
    limited = ScoringServer(*task.scoring())
    with stand_in_gpus(jax.devices(), (small + max(peaks)) // 2, share=1):
        split = [limited.submit(body) for body in bodies]
        limited.compile_waiting()
        gc.collect()
        assert max(compiled, key=operator.itemgetter(0))[1]() is None
        with Compiles(None) as warm:
            limited.run()
    sized = sum(value for name, value in limited.metrics().items() if name.endswith("/passes"))
    assert warm.count == 0 and 1 < sized < passes, limited.metrics()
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
    from dew.nn.kernels.options import release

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
    """Warm-up and live admission retain the same prefix when a window fills or the ladder cuts a pass."""
    from dew.decision.task import PassPlan

    requests = ["Is the site down?", "We were billed twice.", "Cancel my plan."]
    for counts, n in (((1, 2, 8), 3), ((1,), 2)):
        task = replace(decide, budget=replace(decide.budget, lengths=1, counts=counts))
        length, bodies, rows = full_window_requests(task, requests[:n])
        answered = []
        if n == 3:
            plan = PassPlan.holding(task, rows)
            cut = plan.final(rows[:2])
            assert (cut.shape.rows, cut.shape.length, plan.taken()) == (2, length, 2)
        for warm in ((True, False) if n == 2 else (True,)):
            scoring, variables = task.scoring()
            server = ScoringServer(scoring, variables)
            futures = [server.submit(body) for body in bodies]
            if warm:
                server.compile_waiting()
            with Compiles(None) as compiles:
                server.run()
            if n == 2:
                assert scoring.passes.shapes[(1, length)].passes == 2
            else:
                assert not [p for p in compiles.programs if p.kind == "compiled"]
                assert set(scoring.passes.shapes) == {(2, length), (1, length)}
            answered.append([future.result() for future in futures])
        expected = served_alone(task, bodies)
        assert all(result == expected for result in answered)


# ------------------------------------------------- questions over one state, whoever asks them and when

ASKED = SegmentLayout.state_first_row(
    max_len=512, labels=LABELS, unit="whole", blocks=True, segments=(
        Text("Ticket:\n"), State(render="question"), Text("\n\n"),
        Instructions(dict.fromkeys(("choice", "noul", "score"), "Question: {}"), render="question"),
        Text("\nOptions:"),
        OptionLines(line="\n({label}) {name}: {text}", bare="\n({label}) {name}", join="", render="question",
                    level="{}", noul=("yes", "no"), noul_first="false", values=Values(empty="")),
        AnswerCue(template="\nAnswer: (")))
"""A row a question in two blocks, the ticket and the question from its header on, read at its answer cue."""
TICKET, ANOTHER = "the site is down and every page answers error 500 since noon", "charged twice"
WIRE = {
    "team": {"type": "choice", "instructions": "Which team?",
             "criteria": {"billing": "payments", "technical": "outages", "sales": "pricing"}},
    "urgent": {"type": "noul", "instructions": "Is it urgent?"},
    "severity": {"type": "score", "instructions": "How severe?", "criteria": ["none", "minor", "major"]}}
"""`TEAM`, `URGENT` and `SEVERITY` as a request's body asks them."""


def _hybrid(dtype, **fields) -> CausalTransformer:
    """A gated delta net beside attention that reads each block whole, every layer run three times over,
    each later pass reading the earlier ones' residuals."""
    return CausalTransformer(**{
        "vocab_size": 256, "emb_features": 32, "num_layers": 2, "num_heads": 2, "head_dim": 16,
        "mlp_features": 64, "max_seq_len": ASKED.max_len, "dtype": dtype,
        "layer_types": ("linear_attention", "full_attention"),
        "kinds": {"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
                      "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
                      "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}}},
                  "full_attention": {"mixer": {"class": "attention", "fields": {
                      "bidirectional_blocks": True}}}},
        "loop": Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(knots=2, anchor_shift=True))),
        **fields})


def _asking(dtype="float32", **fields) -> DecisionObjective:
    return DecisionObjective(_hybrid(dtype, **fields), tokenizer=TOKENIZER, specials=SPECIALS, layout=ASKED,
                             head=LabelReadout(32, LABELS.ids(TOKENIZER, 3)).clone(dtype=dtype))


@functools.cache
def _mover(**fields):
    """`_hybrid`'s weights drawn and moved off their initialization, one program for every seed: a program
    built a draw was traced and lowered again each draw (157 of a check's 243 s)."""
    @jax.jit
    def moved(key):
        variables = _asking(**fields).init(key)
        leaves, tree = jax.tree.flatten(variables)
        keys = jax.random.split(jax.random.fold_in(key, 1), len(leaves))
        return jax.tree.unflatten(tree, [
            leaf + 0.05 * jax.random.normal(key, leaf.shape, leaf.dtype)
            if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
            for leaf, key in zip(leaves, keys, strict=True)])
    return moved


@functools.cache
def _drawn(seed: int, **fields):
    """`_hybrid`'s weights moved off their initialization, where its reads of earlier passes add nothing."""
    return _mover(**fields)(jax.random.key(seed))


def _numbers(responses) -> list[list[float]]:
    """Every answer's own numbers, a noul's one probability or its options', of response bodies."""
    return [[answer["noul"]] if answer["type"] == "noul" else list(answer["probabilities"].values())
            for response in responses for answer in response["answers"].values()]


def _cast(variables, dtype):
    return jax.tree.map(lambda leaf: np.asarray(leaf, dtype)
                        if jnp.issubdtype(leaf.dtype, jnp.floating) else np.asarray(leaf), variables)


def _task(dtype="float32", seed: int = 0, *, shared: bool = True, **fields) -> Decide:
    """The task of `_hybrid` in `dtype`: a request's questions over one state, or a row a question."""
    return Decide(_asking(dtype, **fields).model, _cast(_drawn(seed, **fields), dtype),
                  ASKED if shared else replace(ASKED, shared_state=1), TOKENIZER, SPECIALS)


@attending("xla")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_questions_over_one_state_decide_as_each_ones_own_row(dtype):
    """Rows in blocks over a looped hybrid whose later passes read the earlier ones: a request's questions
    over one copy of its state, a later request's over the same copy in the same pass, and requests asked
    one after another over the cache a server kept of it (`kept_parts`), computed for the first and read by
    the others, each decide as their own rows do (check 1, against those rows in float64)."""
    bodies = [{"state": state, "questions": {name: WIRE[name] for name in names}} for state, names in (
        (TICKET, ("team", "urgent")), (TICKET, ("severity",)), (ANOTHER, ("team",)))]
    shared, own = (_task(dtype, shared=over).scoring()[0] for over in (True, False))
    kept = _task(dtype).scoring(kept_parts=2)[0]
    wide = _task(jnp.float64, shared=False).scoring()[0]

    def admitted(scoring):
        return [scoring.admit(body).rows for body in bodies]

    assert [[len(row.encoded.questions) for row in rows] for rows in admitted(shared)] == [[2], [1], [1]]
    assert [len(rows) for rows in admitted(own)] == [2, 1, 1]

    def logits(rows, scores):
        return np.concatenate([score.logits[slot, :len(asked.options)]
                               for row, score in zip(rows, scores, strict=True)
                               for slot, asked in enumerate(row.encoded.questions)])

    def together(scoring):
        rows = [row for own in admitted(scoring) for row in own]
        return as_given(lambda variables: logits(rows, scoring.forward(variables, rows)))

    @as_given
    def one_by_one(variables):
        return np.concatenate([logits(rows, kept.forward(variables, rows)) for rows in admitted(kept)])

    @as_given
    def truth(variables):
        with jax.enable_x64(new_val=True):
            return together(wide)(_cast(variables, np.float64))

    for label, arm in (("beside one another", together(shared)), ("over a kept part", one_by_one)):
        assert_as_exact(arm, dew_path(together(own)), lambda seed: (_cast(_drawn(seed), dtype),),
                        f"questions over one state, {label}, {dtype}", seeds=16, truth_fn=truth)
    parts = kept.metrics()
    assert parts["served/kept_parts/computed"] < parts["served/kept_parts/reads"]


@attending("xla")
def test_requests_over_one_state_run_in_one_window_unless_each_row_stops_alone():
    """Three requests over a state longer than half the window, one window a pass: they take one pass over
    one copy of the state, each answered as alone; a pass that stops each row on its own answers
    (`ConfidenceExit`) keeps them apart, a pass each."""
    task = replace(_task(), budget=Budget(ASKED.max_len, 1, 4, lengths=1, counts=("most",)))
    bodies = [{"state": TICKET * 4, "questions": {name: WIRE[name]}}
              for name in ("urgent", "severity", "urgent")]

    def served(scoring):
        server = ScoringServer(*scoring)
        futures = [server.submit(body) for body in bodies]
        server.run()
        passes = sum(value for name, value in server.metrics().items() if name.endswith("/passes"))
        return passes, [future.result() for future in futures]

    alone = [task.systemone(body) for body in bodies]
    passes, answers = served(task.scoring())
    assert passes == 1
    for got, want in zip(_numbers(answers), _numbers(alone), strict=True):
        assert_rows_near([got], [want], "requests over one state", scaled=2e-4)
    assert served(task.scoring(confidence_exit=ConfidenceExit(1.0)))[0] == len(bodies)


def asked_one(server, state: str, name: str) -> tuple[dict, float | None]:
    """`server`'s response to one request over `state` asking `name`, served alone, and how many parts it
    has computed (`KeptParts.metrics`)."""
    future = server.submit({"state": state, "questions": {name: WIRE[name]}})
    server.run()
    return future.result(), server.metrics().get("served/kept_parts/computed")


@attending("xla")
def test_a_server_computes_a_kept_state_again_only_past_its_count_or_under_new_weights():
    """A server keeping one state's cache computes it for the first request over it alone, again once another
    state took its place, and again under reloaded weights, whose answers a fresh server of those weights
    gives; compiled ahead, it compiles nothing as it serves. A task whose loop stops rows apart, and one
    whose rows share no state, are refused."""
    stated = Budget(options=4, lengths=2, counts=("most",))
    first, second = (replace(_task(seed=seed), budget=stated) for seed in (0, 1))
    server = ScoringServer.from_task(*first.scoring(kept_parts=1), ahead=True)

    with Compiles(None) as compiles:
        answers = [asked_one(server, state, name) for state, name in (
            (TICKET, "team"), (TICKET, "urgent"), (TICKET, "team"), (ANOTHER, "team"), (TICKET, "team"))]
    assert compiles.count == 0, compiles.programs
    assert [computed for _, computed in answers] == [1, 1, 1, 2, 3]
    assert answers[0][0] == answers[2][0] == answers[4][0]
    scoring, variables = second.scoring(kept_parts=1)
    server.reload(server.task, variables)
    assert asked_one(server, TICKET, "team") == (
        asked_one(ScoringServer(scoring, variables), TICKET, "team")[0], 4)
    with pytest.raises(ValueError):
        first.scoring(kept_parts=1, confidence_exit=ConfidenceExit())
    with pytest.raises(ValueError):
        _task(shared=False).scoring(kept_parts=1)


def _peer(peer: str, own: list[int]) -> list[int]:
    """A pool peer's vote beside `own` (`KeptParts.votes`): of whether its pass continues a part, or runs over
    none, of its fill (a miss, a length, whether its part holds blocks) or of a pass's shape (whether its rows
    fit each declared shape, then its option and question widths)."""
    if len(own) == 2:
        return [int(peer == "holds no part"), int(peer != "holds no part")]
    if peer == "over no part":
        return [0, 0, 0] if len(own) == 3 else [1] * (len(own) - 2) + [0, 0]
    return [peer == "holds no part", *own[1:]]


@pytest.mark.parametrize("peer", ["holds no part", "continues none", "over no part"])
def test_a_pooled_server_fills_and_continues_its_parts_as_its_pool_agrees(peer):
    """A server keeping parts over a pool's weights runs each pass as every process does (`KeptParts.votes`,
    a peer's vote beside its own): a peer whose part is not held has the pool fill, this process keeping the
    part it holds; a peer whose pass continues no part, or runs over none, has it continue its held part
    still and pad the whole pass the peer's rows run at the pool's shape, a peer over no part filling nothing
    (one fill, this process's first, among three continuations and three padded passes), and a fill a peer's
    miss asks padded where this process holds its part. Each answers as a
    server keeping none does (rows 19871, 19896, 19897, 19931, 19932: a pool's server kept none, then one peer
    over no part discarded every process's held part, then filled them again every pass)."""
    task = replace(_task(seed=0), budget=Budget(options=4, lengths=2, counts=("most",)))
    plain = ScoringServer(*task.scoring())
    scoring, variables = task.scoring(kept_parts=1)
    assert scoring.kept is not None
    sent: list[list[int]] = []
    scoring.kept.votes = lambda own: (sent.append(own) or own, _peer(peer, own))
    server = ScoringServer(scoring, variables)
    answers = [asked_one(server, TICKET, name) for name in ("team", "team", "urgent")]
    # Its fill votes (a miss, its length, its blocks): its first pass misses, the rest hold the part and
    # ask the pool's fill no length of theirs (row 19999).
    fills = [vote for vote in sent if len(vote) == 3]
    assert [vote[:2] for vote in fills[1:]] == [[0, 0]] * 2 and fills[0][0] == 1 and fills[0][1] > 0, fills
    alone = [asked_one(plain, TICKET, name)[0] for name in ("team", "team", "urgent")]
    assert [computed for _, computed in answers] == [1, 1, 1]
    # A fill another process's miss asks takes this one's held part in no call: its first miss alone fills.
    passes = sum(value for name, value in server.metrics().items() if name.endswith("/passes"))
    assert passes == {"holds no part": 4, "continues none": 7, "over no part": 7}[peer], server.metrics()
    for (answer, _), want in zip(answers, alone, strict=True):
        assert_rows_near(np.asarray(_numbers([answer])), np.asarray(_numbers([want])), peer, scaled=1e-5)


def test_a_kept_part_continues_sibling_questions_as_each_request_asks_them():
    """Two requests over one kept state, each asking two questions of which the second reads the first
    (`siblings`), their first alike, answer in one pass over the part as a server keeping none answers them
    (row 19902: their first questions' own documents, read again as a shared part, joined the second
    request's to the first's and read its question off other tokens)."""
    layout = replace(ASKED, shared_state=4, siblings=True)
    task = replace(_task(seed=0), layout=layout, budget=Budget(options=4, lengths=2, counts=("most",)))
    bodies = [{"state": TICKET, "questions": {name: WIRE[name] for name in names}}
              for names in (("team", "urgent"), ("team", "severity"))]

    def answered(server) -> list[dict]:
        futures = [server.submit(body) for body in bodies]
        server.run()
        return [future.result() for future in futures]

    kept = ScoringServer(*task.scoring(kept_parts=1))
    for got, want in zip(answered(kept), answered(ScoringServer(*task.scoring())), strict=True):
        for numbers, alone in zip(_numbers([got]), _numbers([want]), strict=True):
            assert_rows_near(np.asarray(numbers), np.asarray(alone), "a kept sibling", scaled=1e-5)
    assert kept.metrics().get("served/kept_parts/computed") == 1


def test_kept_parts_hold_no_weights_a_reload_let_go():
    """The parts a server keeps (`KeptParts`) hold the weights that computed them weakly: weights let go, as
    a reload lets the served ones go, are freed before the next pass, which computes the part again under the
    weights it reads."""
    import gc
    import weakref

    from dew.decision.passes import PassTokens
    from dew.decision.shared_state import shared_part

    task = replace(_task(seed=0), budget=Budget(options=4, lengths=2, counts=("most",)))
    scoring, variables = task.scoring(kept_parts=1)
    [rows] = task.rows([(TICKET, {"team": TEAM, "urgent": URGENT})])
    shared, kept = shared_part(rows[0]), scoring.kept
    assert kept is not None and shared is not None

    def read(weights) -> None:
        kept.read(weights, shared, kept.fill(kept.weighed(weights), shared), counted=PassTokens())

    fresh = jax.tree.map(jnp.copy, variables)
    held = weakref.ref(jax.tree.leaves(fresh)[0])
    read(fresh)
    del fresh
    gc.collect()
    assert held() is None
    read(variables)
    assert kept.computed == 2


@attending("xla")
def test_a_loop_whose_exit_gate_pools_a_row_is_asked_a_question_a_row():
    """An exit gate that pools each row's tokens would read a question's own part without its state, so a
    request's questions lie a row each and the task answers them."""
    task = _task(loop=Loop(3, step_norm=False, exit_gate=True, exit_by="row"))
    questions = {"team": TEAM, "urgent": URGENT, "severity": SEVERITY}
    [rows] = task.rows([(TICKET, questions)])
    assert [len(row.questions) for row in rows] == [1, 1, 1]
    assert set(task(TICKET, questions)) == set(questions)


# ------------------------------------------------- the served endpoint


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("serve_decisions", ROOT / "examples" / "serve_decisions.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@attending("xla")
def test_the_endpoint_answers_its_first_request_with_every_pass_compiled(example):
    """The server a low-latency deployment asks for (one window a pass, its options stated, every pass
    compiled ahead, a request's questions over one state whatever its run laid, its loop at two passes)
    compiles nothing for its first requests, stepped here where the test's settings hold, and answers what
    the task at two passes answers; over HTTP it answers alike, and refuses a request without its key and
    one it would have to cut."""
    from starlette.testclient import TestClient

    task = _task(shared=False)
    options = example.Options(batch_rows=1, batch_options=4, batch_lengths=2, batch_counts=("most",),
                              ahead=True, shared_state=True, passes=2, whole=True)
    configured = example.configured(task, options)
    [[row]] = configured.rows([(TICKET, {"team": TEAM, "urgent": URGENT, "severity": SEVERITY})])
    assert len(row.questions) == 3
    body = {"state": TICKET, "questions": WIRE}
    server = example.served(task, options)
    with Compiles(None) as compiles:
        futures = [server.submit(sent) for sent in (
            body, {"state": ANOTHER, "questions": {"team": WIRE["team"]}})]
        server.run()
    assert compiles.count == 0, compiles.programs
    looped = replace(task, model=replace(task.model, backbone=task.model.backbone.with_passes(2)))
    first = futures[0].result()
    with TestClient(example.app(server, api_key="key"), headers={"Authorization": "Bearer key"}) as client:
        response = client.post("/v1/systemone", json=body)
        assert response.status_code == 200
        assert client.post("/v1/systemone", json={**body, "state": TICKET * 9}).status_code == 422
        assert client.post("/v1/systemone", json=body, headers={"Authorization": ""}).status_code == 401
        assert client.get("/health").json() == {"model": task.name}
    for answered in (first, response.json()):
        for got, want in zip(_numbers([answered]), _numbers([looped.systemone(body)]), strict=True):
            assert_rows_near([got], [want], "a served request", scaled=2e-4)


@attending("xla")
def test_the_endpoints_options_reach_the_task_or_are_refused(example, decide):
    """A confidence exit stops the loop, kept states are read, and a routed model's experts serve packed as
    MXFP8 in fewer bytes; an option the task cannot honour refuses to start."""
    task = _task()
    body = {"state": TICKET, "questions": {"team": WIRE["team"]}}

    def answered(task, **options):
        server = example.served(task, example.Options(**options))
        futures = [server.submit(body) for _ in range(2)]
        server.run()
        assert futures[0].result() == futures[1].result()
        return server.metrics()

    assert answered(task, confidence_exit=0.01, exit_after=1)
    assert answered(task, kept_parts=1)["served/kept_parts/computed"] == 1
    routed = _task(mixture=Mixture(experts=4, top_k=2, expert_features=32))
    packed = example.configured(routed, example.Options(quantization="mxfp8"))
    assert (sum(leaf.nbytes for leaf in jax.tree.leaves(packed.variables))
            < sum(leaf.nbytes for leaf in jax.tree.leaves(routed.variables)))
    answered(routed, quantization="mxfp8")
    for refused, options in (
            (decide, {"shared_state": True}), (decide, {"passes": 2}), (decide, {"kept_parts": 1}),
            (decide, {"ahead": True}), (task, {"passes": 0}), (task, {"exit_after": 1}),
            (task, {"quantization": "mxfp8"})):
        with pytest.raises(ValueError):
            example.served(refused, example.Options(**options))
