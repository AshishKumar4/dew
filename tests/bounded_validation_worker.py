"""Workers for a pool whose held-out split holds a token past its model's table on one rank's share: each
process a rank of a fit that scores it every step.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from collections.abc import Callable

from multiprocess_worker import SHARDED, VOCAB, token_data, token_trainer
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
    a `PeerFailure` at the read's agreement: every rank meets the close's agreement after it, rank 1 saying
    its interrupt, so its peer stops on the cancellation it names there (`_close_source`, row 17357: rank 1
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


MODES = {"bounded_validation": bounded_validation, "survived_validation": survived_validation,
         "evicted_validation": evicted_validation, "interrupted_validation": interrupted_validation,
         "interrupted_early_validation": interrupted_early_validation,
         "unrestored_validation": unrestored_validation, "halted_close_run": halted_close_run,
         "interrupted_read_run": interrupted_read_run, "agreed_read_run": agreed_read_run}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--name", default="worker")
    parser.add_argument("--tokens", help="the committed token store the run trains on")
    parser.add_argument("--held-tokens", help="the committed token store it validates on")
    parser.add_argument("--seq-len", type=int, default=4)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
