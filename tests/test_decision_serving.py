"""examples/serve_decisions.py: Jev's endpoint over Starlette, on Laya's toy checkpoint."""

import functools
import gc
import importlib.util
import json
import operator
import sys
import weakref
from dataclasses import dataclass, fields, replace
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
from dew.decision.inputs import DecisionInputs
from dew.decision.layout import AnswerCue, Instructions, OptionLines, SegmentLayout, State, Text, Values
from dew.decision.objective import DecisionObjective
from dew.decision.task import Budget, WireScoring, whole_blocks_of
from dew.inference import Engine, ScoringServer
from dew.nn.backbones.causal_transformer import CausalTransformer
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
    with stand_in_gpus(jax.devices(), 1, share=1), pytest.raises(MemoryError):
        ScoringServer.from_task(*stated.scoring(), ahead=True)

    @dataclass(frozen=True)
    class Full(WireScoring):
        """The task's serving on a device with room for a pass and none for what compiles behind it."""

        def compile(self, variables):
            raise MemoryError("no room for the programs behind the first pass")

    scored, variables = stated.scoring()
    short = Full(**{each.name: getattr(scored, each.name) for each in fields(scored) if each.init})
    for wait_for in (ScoringServer.warmed, ScoringServer.run):
        lazy = ScoringServer.from_task(short, variables)
        initial = lazy.submit(bodies[0])
        if wait_for is ScoringServer.warmed:
            # Stepped as an engine steps it: its first pass starts the rest compiling behind.
            lazy.step()
        with pytest.raises(MemoryError):
            wait_for(lazy)
        final = lazy.submit(bodies[0])
        lazy.step()
        assert initial.result() == final.result() == futures[0].result()


@attending("xla")
def test_a_data_url_of_no_payload_is_its_own_requests_refusal(decide):
    """A request whose image is a `data:` URL with nothing past its header takes that refusal in its place,
    and the request beside it is answered: it ended the whole batch."""
    name = next(iter(REQUEST["questions"]))
    body = {"state": "Is the site down?", "questions": {name: REQUEST["questions"][name]}}
    refused, answered = decide.systemone([{**body, "images": ["data:image/png;base64"]}, body])
    assert isinstance(refused, ValueError)
    assert answered == decide.systemone(body)


def test_a_laya_release_of_an_unknown_option_layout_is_refused(tmp_path):
    """A Laya checkpoint whose config spells an option layout Laya has none of is refused as it loads, where
    it was read as the default one."""
    import shutil

    from dew.decision.laya import CONFIG_FILE

    release = tmp_path / "release"
    shutil.copytree(FIXTURES / "tiny", release)
    stated = json.loads((release / CONFIG_FILE).read_text())
    (release / CONFIG_FILE).write_text(json.dumps({**stated, "option_layout": "diagonal"}))
    with pytest.raises(ValueError):
        Decide.from_pretrained(release)


@attending("xla")
def test_a_server_stepped_by_an_engine_compiles_its_declared_passes_behind_the_first(decide):
    """A lazy server an engine steps, never run to its end, compiles the rest of its declared programs behind
    its first pass. A request whose row is longer than its budget's tokens, though its layout's window holds
    it, is refused as it is admitted, where its pass ran past the budget."""
    from dew.decision import Question

    task = replace(decide, budget=replace(decide.budget, options=4, lengths=2, counts=(1,), rows=2))
    name = next(iter(REQUEST["questions"]))
    body = {"state": "Is the site down?", "questions": {name: REQUEST["questions"][name]}}
    whole = ScoringServer.from_task(*task.scoring(), ahead=True)
    lazy = ScoringServer.from_task(*task.scoring())
    engine = Engine(lazy)
    engine.start()
    first = lazy.submit(body)
    assert first.result(timeout=300)
    engine.close()
    assert set(map(repr, lazy.programs)) >= set(map(repr, whole.programs))

    question = {name: Question.from_wire(REQUEST["questions"][name])}
    ((row,),) = task.rows([(body["state"], question)])
    between = (len(row.tokens) + task.layout.max_len) // 2
    server = ScoringServer(*replace(task, budget=replace(task.budget, tokens=between)).scoring())
    with pytest.raises(ValueError):
        server.submit({**body, "state": "the site is down " * task.layout.max_len})
    held = server.submit(body)
    server.run()
    assert held.result() == first.result()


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


def test_an_image_rows_grid_states_its_whole_row_block_as_a_packed_window_does():
    """A row collated alone, as a request with images is scored, states that its one block is the whole row
    where its layout splits it so, which its backbone reads by the non-causal attention a packed window
    takes; a layout of two blocks a row states none."""
    whole = replace(ASKED, split="whole")
    for layout in (whole, ASKED):
        rows = layout.rows(TOKENIZER, SPECIALS, TICKET, {"team": TEAM})
        inputs = DecisionInputs.collate(rows, SPECIALS.pad, whole_blocks=whole_blocks_of(layout))
        assert inputs.blocks is not None and inputs.whole_blocks == (layout is whole)
        real = np.asarray(inputs.blocks)[np.asarray(inputs.valid)]
        assert (len(np.unique(real)) == 1) == (layout is whole)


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
