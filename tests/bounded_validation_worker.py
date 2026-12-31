"""Workers for a pool whose held-out split holds a token past its model's table on one rank's share: each
process a rank of a fit that scores it every step.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from collections.abc import Callable

from multiprocess_worker import BATCH, SHARDED, VOCAB, token_data, token_trainer
from process_support import serve_mode, worker_parser


def bounded_validation(args) -> dict:
    """The refusal this rank meets, by its type, every rank refusing together; None where it trained."""
    from dew.data.dataset import Loading

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    try:
        trainer.fit(data, steps=2, eval_every=1, log_every=1)
    except Exception as error:  # the refusal itself is the report
        return {"refused": type(error).__name__}
    return {"refused": None}


def survived_validation(args) -> dict:
    """The step this rank's fit ends at, its first four evaluations each failing on rank 1 alone in work the
    rank does on its own: its rows' token count (`evaluation._counted_tokens`), the weights it brings to its
    devices (`Evaluator.averaged`), before the evaluation's first collective, its peer inside it, and past its
    last, as a score the rank finishes on its host: every rank agrees each outcome and trains past it
    (`Evaluator.survived`, `dew._coordination.agreed_outcome`), none waiting on a peer that left, to a fifth
    update past them; and the steps whose failure it went on past (`survivals`)."""
    import jax

    from dew.training import evaluation

    counted, averaged, failed = evaluation._counted_tokens, evaluation.Evaluator.averaged, []
    scored = evaluation.Evaluator.evaluation

    def failing(objective, held, tokens):
        if jax.process_index() == 1 and not failed:
            failed.append("counted")
            raise RuntimeError("a row's token count this rank cannot read")
        return counted(objective, held, tokens)

    def unplaced(self, state, shardings):
        if jax.process_index() == 1 and failed == ["counted"]:
            failed.append("averaged")
            raise RuntimeError("an average this rank cannot bring to its devices")
        return averaged(self, state, shardings)

    def evaluated(self, *args, **options):
        failing_here = jax.process_index() == 1
        if failing_here and failed == ["counted", "averaged"]:
            failed.append("begun")
            raise RuntimeError("an evaluation this rank cannot begin")
        made = scored(self, *args, **options)
        if failing_here and failed == ["counted", "averaged", "begun"]:
            failed.append("finished")
            raise RuntimeError("a score this rank cannot finish on its host")
        return made

    evaluation._counted_tokens, evaluation.Evaluator.averaged = failing, unplaced
    evaluation.Evaluator.evaluation = evaluated
    agreed = survivals()
    return {"step": scored_fit(args, steps=5), "survived": agreed}


def survivals() -> list[int]:
    """The steps whose evaluation's failure this rank went on past (`Evaluator._survived`), as it goes on."""
    from dew.training import evaluation

    survived, agreed = evaluation.Evaluator._survived, []

    def noted(self, failure, run, step, phase):
        agreed.append(int(step))
        return survived(self, failure, run, step, phase)

    evaluation.Evaluator._survived = noted
    return agreed


def evicted_validation(args) -> dict:
    """The step this rank's fit ends at, keeping its average in the host's memory: its first evaluation fails
    on rank 1 alone as the average comes to the devices in the live weights' place, after every rank freed
    them (`Evaluator.evicted`); every rank puts its live weights back (`Evaluator.restored`) and trains on,
    its next steps reading them."""
    import jax

    from dew.training import evaluation

    fetched, failed = evaluation.fetched, []

    def unfetched(tree, placement):
        # Fetched on every rank, as every rank's transfer of its own shards is, then refused on one.
        held = fetched(tree, placement)
        if jax.process_index() == 1 and not failed:
            failed.append("fetched")
            raise RuntimeError("an average this rank cannot hold on its devices")
        return held

    evaluation.fetched = unfetched
    agreed = survivals()
    if jax.process_index() != 1:
        return {"step": hosted_fit(args), "survived": agreed}
    # Rank 1's fit runs inside a handler of its caller's own failure, which its run takes for none of its own
    # (`Trainer.fit`'s close): every rank trains and closes alike.
    try:
        raise LookupError("a failure this rank's caller is handling")
    except LookupError:
        return {"step": hosted_fit(args), "survived": agreed}


def hosted_fit(args) -> int:
    """The step a fit scoring every step ends at, keeping its average in the host's memory, which its
    evaluations score with the live weights off the devices (`Evaluator.evicted`)."""
    import dataclasses

    import jax
    import optax

    from dew.data.dataset import Loading
    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import MeshSpec, Trainer

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=4,
                         num_kv_heads=2, mlp_features=64, max_seq_len=args.seq_len)
    hosted = dataclasses.replace(SHARDED, layout=dataclasses.replace(SHARDED.layout, host=("ema",)))
    trainer = Trainer(LMObjective(model, args.seq_len, ema_decay=0.5), optax.sgd(0.1), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=1), advanced=hosted)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return int(trainer.fit(data, steps=3, eval_every=1, log_every=1).step)


def finishing(failure: BaseException, *, before: bool = False) -> None:
    """Rank 1's first evaluation raises `failure` past its last collective, as a score the rank finishes on
    its host would; or, `before`, ahead of its first, its peers each meeting the evaluation's first
    agreement as it meets their outcome (`dew._coordination.agreed_outcome`)."""
    import jax

    from dew.training import evaluation

    scored, failed = evaluation.Evaluator.evaluation, []

    def finished(self, *args, **options):
        failing = jax.process_index() == 1 and not failed
        if failing and before:
            failed.append(failure)
            raise failure
        made = scored(self, *args, **options)
        if failing:
            failed.append(failure)
            raise failure
        return made

    evaluation.Evaluator.evaluation = finished


def scored_fit(args, steps: int = 3) -> int:
    """The step a fit of `steps` steps scoring every step ends at."""
    from dew.data.dataset import Loading

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return int(trainer.fit(data, steps=steps, eval_every=1, log_every=1).step)


UNPLACED = "live weights this rank cannot put back on its devices"
"""The failure rank 1's rollback raises (`unrestoring`), which a note on the failure a fit stops on names."""


def stopped[R](fit: Callable[[], R]) -> dict:
    """What stopped this rank's `fit`, by its type and the agreement a peer's failure was heard at (a
    `PeerFailure`'s or `PeerCancelled`'s phase), and whether a note on it names the rollback's injected
    failure (`UNPLACED`, a cleanup's failure on top of it); None where it ran to its end."""
    from dew.distributed import PeerCancelled

    try:
        fit()
    except (Exception, KeyboardInterrupt, PeerCancelled) as stop:  # the stop itself is the report
        notes = getattr(stop, "__notes__", ())
        return {"stopped": type(stop).__name__, "phase": getattr(stop, "phase", None),
                "noted": any(UNPLACED in note for note in notes)}
    return {"stopped": None, "phase": None, "noted": False}


def interrupted_validation(args) -> dict:
    """What stopped this rank's fit, keeping its average in the host's memory, its first evaluation
    interrupted on rank 1 alone past its last collective (`finishing`), and its live weights then put back on
    no device of that rank (`unrestoring`): an interrupt is fatal, so every rank stops there, rank 1 on its
    interrupt, the rollback's failure noted on it, and its peer on the failure it names
    (`Evaluator.rejoined`)."""
    finishing(KeyboardInterrupt())
    unrestoring()
    return stopped(lambda: hosted_fit(args))


def interrupted_early_validation(args) -> dict:
    """What stopped this rank's fit, its first evaluation interrupted on rank 1 alone before its first
    collective, its peer inside it (`finishing`): every rank stops there, as past its last."""
    finishing(KeyboardInterrupt(), before=True)
    return stopped(lambda: scored_fit(args))


def unrestored_validation(args) -> dict:
    """What stopped this rank's fit, keeping its average in the host's memory, rank 1 alone failing to put
    its live weights back on its devices after its first evaluation (`Evaluator.restored`): every rank
    agrees the weights are back before any trains on, so every rank stops there, rank 1 on its failure and
    its peer on the failure it names, none training into a step its peer left; rank 1's fit called inside a
    handler of its caller's own failure, which no cleanup takes for the evaluation's (row 17321)."""
    import jax

    unrestoring()

    def fit() -> int:
        if jax.process_index() != 1:
            return hosted_fit(args)
        try:
            raise LookupError("a failure this rank's caller is handling")
        except LookupError:
            return hosted_fit(args)

    return stopped(fit)


def unrestoring() -> None:
    """Rank 1's first evaluation puts its live weights back on none of its devices (`Evaluator.restored`)."""
    import jax

    from dew.training import evaluation

    restored, failed = evaluation.Evaluator.restored, []

    def unplaced(self, state, shardings, hosted):
        if jax.process_index() == 1 and hosted and not failed:
            failed.append("restored")
            raise RuntimeError(UNPLACED)
        return restored(self, state, shardings, hosted)

    evaluation.Evaluator.restored = unplaced


def halted_close_run(args) -> dict:
    """What stopped this rank's direct scoring (`Evaluation.run`, no trainer's outcome after it), its
    validation read failing on rank 1 alone, which every rank agrees, and rank 1's read then interrupted as
    it closes: the close's fatal outcome is agreed after the read's, so every rank stops, rank 1 on its
    interrupt and its peer on the failure it names at the close (`_close_source`, row 17357: the peer stopped
    on the recoverable read's failure alone)."""
    return halted_scoring(args, RuntimeError("a validation batch this rank cannot read"), KeyboardInterrupt())


def interrupted_read_run(args) -> dict:
    """What stopped this rank's direct scoring, rank 1's validation read interrupted, which its peer meets as
    a `PeerCancelled` at the read's agreement: every rank meets the close's agreement after it, each saying
    the cancellation it came with, so its peer stops on the one it heard (`_close_source`, row 17357: rank 1
    left the agreement its peer entered)."""
    return halted_scoring(args, KeyboardInterrupt(), None)


def agreed_read_run(args) -> dict:
    """`interrupted_read_run`'s, its caller scoring inside an agreement of its own (`dew.distributed.agreed`,
    as a hook that reads on the host runs its work): every rank unwinds through it with the round every rank
    took already, none taking its round alone (row 17461's review: the peer, its cancellation unheard,
    waited there for its interrupted peer)."""
    return halted_scoring(args, KeyboardInterrupt(), None, agree=True)


def halted_scoring(args, read: BaseException, close: BaseException | None, *, agree: bool = False) -> dict:
    """What stopped this rank's direct scoring (`Evaluation.run`) of a validation read that raises `read` on
    rank 1 alone, its close there `close` (None: as it closes), by a caller that goes on past an ordinary
    scoring failure (`Exception`) to its next split, which it names where it went on (`went_on`), scoring
    inside an agreement of its own where `agree`."""
    import jax

    from dew.data.dataset import Loading
    from dew.distributed import agreed
    from dew.training.evaluation import Evaluation

    rank = jax.process_index()

    class Halting:
        def __init__(self, held) -> None:
            self.held = held

        def __iter__(self):
            return self

        def __next__(self):
            if rank == 1:
                raise read
            return next(self.held)

        def close(self) -> None:
            if rank == 1 and close is not None:
                raise close
            self.held.close()

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    state, _, _ = trainer.place()
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    assert data.val is not None
    val = data.val
    went_on: list[str] = []

    def scored() -> None:
        Evaluation.run(trainer.objective, state.variables, lambda partition: Halting(iter(val(partition))),
                       key=state.key, loss=True, mesh=trainer.device_mesh)

    def caller() -> None:
        try:
            agreed("the caller's scoring", scored) if agree else scored()
        except Exception as ordinary:  # a caller's own policy: it scores its next split (row 17461)
            went_on.append(type(ordinary).__name__)

    return {**stopped(caller), "went_on": went_on}


def interrupted_survived_validation(args) -> dict:
    """What stopped this rank's fit, which goes on past an evaluation's failure, its first evaluation failing
    on rank 0 alone on its host (an `OSError` past its last collective) and rank 1 interrupted inside that
    evaluation's agreed outcome (`agreed_outcome`'s vote): the fit holds the interrupt through the vote and
    the survival every rank then goes through (`Evaluator._survived`), and it lands where the pool stops
    together between its steps (`_fit.FitRun.boundary`); and the steps whose failure it went on past."""
    import signal

    import jax

    from dew import _coordination
    from dew.training import evaluation

    scored, voting, agree = evaluation.Evaluator.evaluation, evaluation.agreed_outcome, _coordination._round
    failed, voted, interrupted = [], [], []

    def evaluated(self, *args, **options):
        made = scored(self, *args, **options)
        if jax.process_index() == 0 and not failed:
            failed.append(True)
            raise OSError("a score this rank cannot write")
        return made

    def outcome(error, **options):
        # The evaluation's own outcome, not its iterator's cleanup.
        voted.append("cleanup" in options["phase"])
        try:
            return voting(error, **options)
        finally:
            voted.pop()

    def agreeing(*args, **options):
        # Inside the first evaluation's outcome vote, on rank 1: an interrupt as its word goes out.
        if jax.process_index() == 1 and voted and not voted[-1] and not interrupted:
            interrupted.append(True)
            signal.raise_signal(signal.SIGINT)
        return agree(*args, **options)

    evaluation.Evaluator.evaluation, evaluation.agreed_outcome = evaluated, outcome
    _coordination._round = agreeing
    agreed = survivals()
    return {**stopped(lambda: scored_fit(args, steps=5)), "survived": agreed}


def interrupted_close(args) -> dict:
    """What each of this rank's fits raises, which return their best model, an interrupt landing on rank 1
    alone inside an agreement of the fit's close: its cleanup's, past which every rank reads the best model
    and reports, the best model's, and its end's once rank 1 has come to it. Then two that end in the caller's
    own work of the state they return (`RunConfig.train(after=)`), which rank 0 alone fails at
    (`failed return`), or is interrupted in (`cancelled return`)."""
    import signal

    import jax

    from dew import _coordination
    from dew.data.dataset import Loading

    agree, interrupting = _coordination._round, []

    def agreeing(word, phase, **options):
        if jax.process_index() != 1 or interrupting != [phase]:
            return agree(word, phase, **options)
        interrupting.clear()
        said = agree(word, phase, **options) if phase == "training run" else None
        signal.raise_signal(signal.SIGINT)
        return said or agree(word, phase, **options)

    report = {}
    _coordination._round = agreeing
    try:
        for phase in ("fit cleanup", "best model", "training run"):
            interrupting[:] = [phase]
            trainer = token_trainer(f"{args.name}-{phase.split()[0]}", args.out.parent, fsdp=1,
                                    seq_len=args.seq_len)
            data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
            report[phase] = stopped(lambda trainer=trainer, data=data: trainer.fit(
                data, steps=4, log_every=1, eval_every=2, checkpoint_every=2, restore_best=True))
    finally:
        _coordination._round = agree
    for ended, failure in (("failed return", OSError("a report this rank cannot write")),
                           ("cancelled return", KeyboardInterrupt())):
        def after(_, failure=failure) -> None:
            if jax.process_index() == 0:
                raise failure

        trainer = token_trainer(f"{args.name}-{ended.split()[0]}", args.out.parent, fsdp=1,
                                seq_len=args.seq_len, checkpoints=None)
        data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
        report[ended] = stopped(lambda trainer=trainer, data=data, after=after: trainer._fit(
            data, steps=1, log_every=1, after=after))
    return report


def swept_pooled_read(args) -> dict:
    """Each landing's outcome on this rank of a fit on the examples clock, whose every read the pool agrees
    (`_fit.pooled_read`), an interrupt landing on rank 1 at each place in the code of its reads, their
    agreement among them (`interrupted_worker.interrupt_sweep`): one landing in a read is that read's failure
    on every rank, and one the fit holds lands in its next read, or past its end (the review of row 20864's
    head: landed before the read, rank 1 left the fit while its peer waited in the read's agreement)."""
    import traceback

    from interrupted_worker import interrupt_sweep

    from dew import _coordination
    from dew.data import presets
    from dew.data.sources.tokens import TokenFiles
    from dew.training import _fit

    raised_with: dict[str, str] = {}
    # The chain the fit bounds to its examples and compiles itself; one trainer's fits, on the step the first
    # compiled, each after a fit an interrupt ended.
    chain = TokenFiles(args.tokens).pipe(presets.token_windows, seq_len=args.seq_len, batch=BATCH)
    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)

    def call(_landing: int) -> str:
        try:
            trainer.fit(chain, examples=2 * BATCH, log_every=1)
        except BaseException as raised:  # each landing's outcome is the report
            raised_with.setdefault(type(raised).__name__, "".join(traceback.format_exception(raised))[-3000:])
            return type(raised).__name__
        return "fit"

    # An agreement's own rounds are swept by the pool's operations (`interrupted_worker`).
    frames = _fit.waited_read, _fit.pooled_read, _fit._Landing.__next__, _coordination.agreed_reads
    return {"swept": interrupt_sweep(args, call, *frames, once=True), "raised": raised_with}


INTERRUPTED_STEPS = 64
"""The steps of `interrupted_steps`' fits: more than a rank runs ahead of the other before both stop, a few,
each step a collective that ends with the other's part of it."""


def interrupted_steps(args) -> dict:
    """How each of this rank's fits ends, of `INTERRUPTED_STEPS` steps over data that never runs out, whose
    reads past the first no pool agrees: what it raises and the steps it ran. An interrupt lands on rank 1
    alone, as a step is dispatched:
    - `middle`: the third;
    - `last`: the last but one, which rank 1 asks at the run's last point between steps, and `end`, the last;
      and `late`, as `last`, rank 0's thread that answers held from the word until its own fit closes, which
      rank 1's does first, once its thread waits for the stop rank 0's count would settle;
    - `handled`: the third, the program's own handler raising nothing, and how often that ran;
    - `preempted`, in a pool running JAX's preemption service: the third, that service's notice reached at
      the next point on both;
    then `whole`, a fit no interrupt lands in, one trainer's all of them. Each beside whether a thread that
    answers outlived the fit; and `words`, what the fits left at the coordination service."""
    import signal
    import threading

    import jax
    from jax.experimental import multihost_utils

    from dew import _coordination
    from dew._coordination import SharedStop, preemption_service
    from dew.data.dataset import Loading
    from dew.training import Trainer

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    dispatched, stepping, reached = [], Trainer._run_step, multihost_utils.reached_preemption_sync_point
    interrupting: list[int] = []

    def stepped(self, *given, **named):
        dispatched.append(len(dispatched) + 1)
        if jax.process_index() == 1 and dispatched[-1] in interrupting:
            signal.raise_signal(signal.SIGINT)
        return stepping(self, *given, **named)

    def ended(*steps: int) -> dict:
        interrupting[:] = steps
        dispatched.clear()
        data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
        raised = None
        try:
            trainer.fit(data, steps=INTERRUPTED_STEPS)
        except BaseException as stop:  # the stop itself is the report
            raised = type(stop).__name__
        return {"raised": raised, "steps": len(dispatched),
                "answering": any(each.name == "dew-shared-stop" for each in threading.enumerate())}

    told, close = SharedStop._told, SharedStop.close
    waits, closes, client = threading.Event(), threading.Event(), _coordination._client()

    def held(self, kind):
        if jax.process_index() == 1 and kind == "stop":
            waits.set()
        elif jax.process_index() == 0:
            closes.wait(60)
        return told(self, kind)

    def closed(self):
        if jax.process_index() == 0:
            client.blocking_key_value_get("late/closed", 60_000)
            closes.set()
            return close(self)
        assert waits.wait(60)
        close(self)
        return client.key_value_set("late/closed", "")

    Trainer._run_step = stepped
    try:
        report = {"middle": ended(3), "last": ended(INTERRUPTED_STEPS - 1), "end": ended(INTERRUPTED_STEPS)}
        SharedStop._told, SharedStop.close = held, closed
        try:
            report["late"] = ended(INTERRUPTED_STEPS - 1)
        finally:
            SharedStop._told, SharedStop.close = told, close
        handled: list[int] = []
        program = signal.signal(signal.SIGINT, lambda number, _: handled.append(number))
        try:
            report["handled"] = {**ended(3), "handled": len(handled)}
        finally:
            signal.signal(signal.SIGINT, program)
        if preemption_service():
            multihost_utils.reached_preemption_sync_point = lambda asked: asked >= 3
            try:
                report["preempted"] = ended(3)
            finally:
                multihost_utils.reached_preemption_sync_point = reached
        report["whole"] = ended()
        multihost_utils.sync_global_devices("every fit closed")
        return {"fits": report, "words": client.key_value_dir_get("dew/stop/")}
    finally:
        Trainer._run_step = stepping


MODES = {"bounded_validation": bounded_validation, "survived_validation": survived_validation,
         "evicted_validation": evicted_validation, "interrupted_validation": interrupted_validation,
         "interrupted_early_validation": interrupted_early_validation,
         "unrestored_validation": unrestored_validation, "halted_close_run": halted_close_run,
         "interrupted_read_run": interrupted_read_run, "agreed_read_run": agreed_read_run,
         "interrupted_survived_validation": interrupted_survived_validation,
         "swept_pooled_read": swept_pooled_read, "interrupted_steps": interrupted_steps,
         "interrupted_close": interrupted_close}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--name", default="worker")
    parser.add_argument("--tokens", help="the committed token store the run trains on")
    parser.add_argument("--held-tokens", help="the committed token store it validates on")
    parser.add_argument("--seq-len", type=int, default=4)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
