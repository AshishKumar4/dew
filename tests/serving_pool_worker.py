"""A pool's serving from one server over its processes' devices, or its refusal of serving from one
process's engine: the modes tests/test_multiprocess.py runs over two processes (`run_pool`'s `script`)."""

import itertools
import threading
from collections.abc import Callable

import numpy as np
from multiprocess_worker import TINY
from process_support import serve_mode, worker_parser
from rl_support import pooled_rollout

from dew.training import TrainerAdvanced


def refused_reloads(server) -> list[bool]:
    """Whether this process saw `server` refuse each of three reloads: of weights the first process alone
    holds; of another mesh's, the first process handed a leaf of misshapen; and of each process's own, the
    first's in half the width."""
    import jax
    import jax.numpy as jnp

    from dew.training import MeshSpec

    first = jax.process_index() == 0
    backwards = MeshSpec(fsdp=jax.device_count()).build(jax.devices()[::-1])
    served, structure = jax.tree.flatten(server.variables)
    lone, others = ([jax.make_array_from_callback(
        leaf.shape, lies, lambda part, leaf=leaf: np.zeros(leaf.shape, leaf.dtype)[part], dtype=leaf.dtype)
        for leaf in served] for lies in (jax.sharding.make_single_device_sharding(jax.devices()[0]),
                                         jax.sharding.NamedSharding(backwards, jax.sharding.PartitionSpec())))
    if first:
        others[-1] = np.zeros((*others[-1].shape, 2), others[-1].dtype)
    own = [jnp.zeros(leaf.shape, jnp.float16 if first and jnp.issubdtype(leaf.dtype, jnp.floating)
                     else leaf.dtype) for leaf in served]
    refused = []
    for leaves in (lone, others, own):
        try:
            server.reload(server._served[0], structure.unflatten(leaves))
            refused.append(False)
        except (ValueError, RuntimeError):  # This process's own refusal, or its peer's.
            refused.append(True)
    return refused


def mode_served_refusals(args) -> dict:
    """Refuse a single-process engine, then score together, before and after refusing reloads
    (`refused_reloads`). Exercise both a full stop and a continuation into a smaller bucket with the schema
    read as context."""
    from dataclasses import replace

    import jax
    from test_confidence_exit import STEPS, TEAM, _tasks, _variables

    from dew.batch import unboxed
    from dew.communicators import CommunicatorRoom
    from dew.decision import Budget, ConfidenceExit
    from dew.decision.task import PassTokens
    from dew.decision.walking import _Walk, admitted_shares
    from dew.distributed.placement import allocated_bytes
    from dew.inference import Engine
    from dew.inference.scoring import ScoringServer
    from dew.nn.kernels.options import compiled_passes, keeping, program
    from dew.telemetry.compiles import Compiles
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=jax.device_count()).build()
    pooled = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def server_for(arm, threshold, placement=pooled):
        weights = jax.tree.map(lambda leaf: jax.make_array_from_callback(
            leaf.shape, placement, lambda index: np.asarray(leaf)[index]), unboxed(_variables(arm, 0)))
        task, _ = _tasks(arm, weights)
        task = replace(task, budget=Budget(lengths=1, counts=(1, 5)))
        wire, held = task.scoring(confidence_exit=ConfidenceExit(threshold))
        return task, ScoringServer(wire, held), wire.passes

    def score(server, state, count, depth):
        replies = [server.submit({"state": state, "questions": {"team": TEAM.wire()}}) for _ in range(count)]
        server.compile_waiting()
        live = []
        with keeping(lambda program, *_: live.append(program.called)):
            server.run()
        assert not live, live
        assert all(reply.result()["answers"]["team"]["exit_pass"] == depth for reply in replies)

    _, server, _ = server_for("labels", 1e-6)
    with Compiles(None) as compiled:
        try:
            Engine(server)
            scoring = None
        except ValueError as error:
            scoring = str(error)
    score(server, "refund", 1, 1)
    refused = refused_reloads(server)
    score(server, "refund", 1, 1)
    task, context, counts = server_for("context", 1.0)
    score(context, "refund " * 128, 3, STEPS)
    assert list(counts.widths.values()) == [{jax.device_count(): STEPS - 1}]
    # Uneven local workloads leave one or more trailing partitions empty on this rank.
    row, = task.rows([("refund " * 128, {"team": TEAM})])[0]
    plan = task._planned([row] * (3 if jax.process_index() == 0 else 4))
    def measured(depths):
        fixed = _Walk()
        calls, = compiled_passes([lambda: fixed.measure(
            lambda: task._forwarded(plan, context.variables, depths=depths))])
        costs = fixed.footprints(calls)
        assert costs[0][1] == replace(fixed, answers=()).footprints(calls)[0][1]
        return costs[-1][1], fixed.answers[0][0]

    one, _ = measured((STEPS,))
    several, earlier = measured((1, STEPS))
    # The later head retains the earlier answer alone, with no extra carry per read.
    assert several == one + allocated_bytes(earlier)
    tokens = PassTokens()
    for _, windows in plan.parts(1):
        task._pass(windows, context.variables, counted=tokens, confidence_exit=ConfidenceExit(1.0))
    assert sum(usage.real for usage in tokens.shapes.values()) == len(plan) * len(row.tokens)
    assert sum(counts[0] for counts in tokens.widths.values()) == STEPS - 1

    # A refusal after both ranks have staged the same operation must leave neither holding
    # the program. The next plan shares that shape on both ranks.
    project = program(lambda x: x * x)
    request = jax.ShapeDtypeStruct((3,), np.float32, sharding=pooled)

    def attempted():
        fixed = project(request)
        if jax.process_index() == 0:
            raise CommunicatorRoom("no capacity", {0: 1}, {0: 0})
        return (fixed,)

    assert admitted_shares(mesh, [attempted]) == [None]
    assert not project.keeps()
    [share] = admitted_shares(mesh, [lambda: (project(request),)])
    assert share is not None and share >= 1
    assert project.keeps()
    # A named mesh of the last process alone. No peer joins its reload, memory planning or sampling.
    if jax.process_index():
        _local_requests(server_for, score)
    return {"scoring": scoring, "compiled": compiled.count, "refused": refused}


def _local_requests(server_for, score):
    import jax
    from model_support import serving_task
    from serving_support import assert_same_draws

    from dew.decision import ConfidenceExit
    from dew.training import MeshSpec
    from dew.training.ahead import stand_in_gpus

    devices = jax.local_devices()[:1]
    local = jax.sharding.NamedSharding(MeshSpec().build(devices), jax.sharding.PartitionSpec())
    task, server, _ = server_for("labels", 1e-6, local)
    server.reload(*task.scoring(confidence_exit=ConfidenceExit(1e-6)))
    with stand_in_gpus(devices, 1 << 40):
        score(server, "refund", 1, 1)
    lone = serving_task()
    placed = lone.bind(jax.device_put(lone.variables, local))
    assert_same_draws(placed("123", 8, key=3), lone("123", 8, key=3))


def _pooled_task(budget):
    """`test_decision_serving`'s task under `budget`, its weights held whole on every process's devices."""
    from dataclasses import replace

    import jax
    from test_decision_serving import _task

    from dew.batch import unboxed
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=jax.device_count()).build()
    pooled = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    task = replace(_task(seed=0), budget=budget)
    return replace(task, variables=jax.tree.map(lambda leaf: jax.make_array_from_callback(
        np.shape(leaf), pooled, lambda index: np.asarray(leaf)[index]), unboxed(task.variables)))


def mode_served_kept_parts(args) -> dict:
    """A server keeping one part over weights both processes hold (`KeptParts.pooled`), each process asking
    over its states in its own order, so a pass finds one process's part held and the other's not: they fill
    and continue together, each process's answers beside a server keeping none's (row 19871). Then the first
    asks two requests at once and the second one, warmed ahead, whole and behind, the second's process padding
    the pass it has no row for (`uneven`, each answer beside its own alone). A server keeping none, whose
    processes ask questions of unlike widths, refuses both passes before either is entered (`unlike`)."""
    import jax
    from test_decision_serving import ANOTHER, TICKET, WIRE, _numbers, asked_one

    from dew._coordination import PoolDiffers
    from dew.decision.task import Budget
    from dew.inference.scoring import ScoringServer

    task = _pooled_task(Budget(options=4, lengths=1, counts=("most",)))
    asks = [(TICKET, "team"), (TICKET, "urgent"), (ANOTHER, "team")]
    order = asks if jax.process_index() == 0 else asks[::-1]
    kept, plain = ScoringServer(*task.scoring(kept_parts=1)), ScoringServer(*task.scoring())
    answers = [asked_one(kept, state, name) for state, name in order]
    alone = [_numbers([asked_one(plain, state, name)[0]]) for state, name in order]
    # Two states, a pass each, or one of them.
    uneven, asks = {}, (0, 2) if jax.process_index() == 0 else (0,)
    for behind in (False, True):
        asked = [kept.submit({"state": state, "questions": {name: WIRE[name]}})
                 for state, name in (order[ask] for ask in asks)]
        kept.compile_waiting(behind=behind)
        kept.run()
        uneven["behind" if behind else "whole"] = [(_numbers([each.result()]), alone[ask])
                                                   for ask, each in zip(asks, asked, strict=True)]
    sized = ScoringServer(*_pooled_task(Budget(options=None, lengths=1, counts=("most",))).scoring())
    name = "team" if jax.process_index() == 0 else "urgent"
    refused = sized.submit({"state": TICKET, "questions": {name: WIRE[name]}})
    try:
        sized.run()
    except PoolDiffers as differs:
        unlike = refused.exception() is differs
    else:
        unlike = False
    return {"computed": [computed for _, computed in answers],
            "numbers": [_numbers([answer]) for answer, _ in answers],
            "alone": alone, "uneven": uneven, "unlike": unlike}


def mode_served_kept_warm(args) -> dict:
    """A server keeping parts over weights both processes hold, each process's request over a part of its own
    pass length (a state past a quarter window, one within it) and a question of its own width (three
    options, two), warmed ahead (`compile_waiting`), then served: the programs its pass compiles as it runs
    (row 19939)."""
    import jax
    from test_decision_serving import ANOTHER, TICKET, WIRE

    from dew.decision.task import Budget
    from dew.inference.scoring import ScoringServer
    from dew.telemetry.compiles import Compiles

    task = _pooled_task(Budget(options=None, lengths=2, counts=("most",)))
    state, name = (" ".join([TICKET] * 3), "team") if jax.process_index() == 0 else (ANOTHER, "urgent")
    server = ScoringServer(*task.scoring(kept_parts=1))
    future = server.submit({"state": state, "questions": {name: WIRE[name]}})
    server.compile_waiting()
    with Compiles(None) as compiles:
        server.run()
    return {"compiled": [program.name for program in compiles.programs if program.kind == "compiled"],
            "answered": bool(future.result())}


def served_run(records: list) -> tuple:
    import jax
    import optax

    from dew.data.dataset import Loader
    from dew.objectives.rl import GRPOObjective, RolloutScheduler
    from dew.sampling import Sampling
    from dew.training import Layout, MeshSpec, Trainer

    processes = jax.process_count()
    model, params, _, local = pooled_rollout()
    rows = len(local["prompt"])
    objective = GRPOObjective(model, seq_len=7, variables=params, behavior_importance=2.0)
    rollout = RolloutScheduler.served(objective, lambda text, record: float(len(text)), tasks=rows, slots=8,
                                      groups=2, max_new_tokens=4, sampling=Sampling(temperature=1.0),
                                      ahead=1, max_lag=2, sync_every=2, log=records.append)
    trainer = Trainer(objective, optax.sgd(0.01), key=jax.random.key(5),
                      mesh=MeshSpec(fsdp=jax.device_count()),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=TINY), rollout=rollout))
    data = Loader(train=lambda partition: itertools.repeat(local), val=None, records=rows * processes,
                  batch=rows * processes)
    return rollout, trainer, rollout.tasks(data)


def mode_served_rollout(args) -> dict:
    """Three updates exercise the lag of a batch submitted a step ahead across a weight push."""
    from dew.inference.rollouts import NativeRolloutServer

    records = []
    rollout, trainer, tasks = served_run(records)
    final = trainer.fit(tasks, steps=3, log_every=1, checkpoint_every=None)
    server = rollout.acquisition.weights
    assert isinstance(server, NativeRolloutServer)
    pooled = server.pooled
    rollout.close()
    return {"step": int(final.step), "pooled": pooled,
            "engines": [thread.name for thread in threading.enumerate()
                        if thread.name.startswith("dew-rollout-server")],
            "groups": [record.groups for record in records], "lags": [record.lag for record in records]}


def mode_served_step_failure(args) -> dict:
    """A served GRPO run over the pool (`served_run`) whose server's second step fails on process 1
    alone, after the step's own agreements (as its settling of a request may, `Server._settle`): every
    process hears it at that step's agreement and stops its server, none waiting on a round the other
    never reads (`NativeRolloutServer.waited`). Each process's report: the error it raised and whether its
    server then refuses a draw as stopped."""
    import jax

    from dew.inference.rollouts import NativeRolloutServer
    from dew.inference.serving import Server

    stepped = Server.step
    calls = []

    def failing(server, *step_args, **step_kwargs):
        calls.append(None)
        stepped(server, *step_args, **step_kwargs)
        if jax.process_index() == 1 and len(calls) == 2:
            raise RuntimeError("an injected step failure")

    Server.step = failing
    rollout, trainer, tasks = served_run([])
    try:
        trainer.fit(tasks, steps=3, log_every=1, checkpoint_every=None)
        raised = None
    except RuntimeError as error:
        raised = f"{type(error).__name__}: {error}"
    server = rollout.acquisition.weights
    assert isinstance(server, NativeRolloutServer)
    try:
        server.submit([3, 4], 2, key=0)
        stopped = None
    except RuntimeError as error:
        stopped = str(error)
    return {"raised": raised, "stopped": stopped}


MODES: dict[str, Callable[..., dict]] = {"served_refusals": mode_served_refusals,
                                         "served_rollout": mode_served_rollout,
                                         "served_step_failure": mode_served_step_failure,
                                         "served_kept_parts": mode_served_kept_parts,
                                         "served_kept_warm": mode_served_kept_warm}


if __name__ == "__main__":
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args())
