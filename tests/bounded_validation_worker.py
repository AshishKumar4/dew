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
    """The step this rank's fit ends at, its first two evaluations each failing on rank 1 alone in work the
    rank does on its own: its rows' token count (`evaluation._counted_tokens`), then the weights it brings to
    its devices (`Evaluator.averaged`): every rank agrees each failure and trains past it
    (`Evaluator.midway`), none waiting on a peer that left."""
    import jax

    from dew.data.dataset import Loading
    from dew.training import evaluation

    counted, averaged, failed = evaluation._counted_tokens, evaluation.Evaluator.averaged, []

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

    evaluation._counted_tokens, evaluation.Evaluator.averaged = failing, unplaced
    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return {"step": int(trainer.fit(data, steps=3, eval_every=1, log_every=1).step)}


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
    return {"step": hosted_fit(args)}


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


def scored_fit(args) -> int:
    """The step a fit scoring every step ends at."""
    from dew.data.dataset import Loading

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return int(trainer.fit(data, steps=3, eval_every=1, log_every=1).step)


def finished_validation(args) -> dict:
    """The step this rank's fit ends at, its first evaluation failing on rank 1 alone past its last
    collective (`finishing`): every rank agrees the evaluation's outcome before any goes on
    (`Evaluator.survived`) and trains past it, none training while its peer says the failure."""
    finishing(RuntimeError("a score this rank cannot finish on its host"))
    return {"step": scored_fit(args)}


def begun_validation(args) -> dict:
    """The step this rank's fit ends at, its first evaluation failing on rank 1 alone before its first
    collective (`finishing`), its peer inside it: every rank agrees the outcome and trains past it."""
    finishing(RuntimeError("an evaluation this rank cannot begin"), before=True)
    return {"step": scored_fit(args)}


def stopped(fit: Callable[[], int]) -> dict:
    """What stopped this rank's `fit`, by its type; None where it trained to its end."""
    try:
        fit()
    except (Exception, KeyboardInterrupt) as stop:  # the stop itself is the report
        return {"stopped": type(stop).__name__}
    return {"stopped": None}


def interrupted_validation(args) -> dict:
    """What stopped this rank's fit, its first evaluation interrupted on rank 1 alone past its last
    collective (`finishing`): an interrupt is fatal, so every rank stops there, rank 1 on its interrupt and
    its peer on the failure it names."""
    finishing(KeyboardInterrupt())
    return stopped(lambda: scored_fit(args))


def interrupted_early_validation(args) -> dict:
    """What stopped this rank's fit, its first evaluation interrupted on rank 1 alone before its first
    collective, its peer inside it (`finishing`): every rank stops there, as past its last."""
    finishing(KeyboardInterrupt(), before=True)
    return stopped(lambda: scored_fit(args))


def unrestored_validation(args) -> dict:
    """What stopped this rank's fit, keeping its average in the host's memory, rank 1 alone failing to put
    its live weights back on its devices after its first evaluation (`Evaluator.restored`): every rank
    agrees the weights are back before any trains on, so every rank stops there, rank 1 on its failure and
    its peer on the failure it names, none training into a step its peer left."""
    import jax

    from dew.training import evaluation

    restored, failed = evaluation.Evaluator.restored, []

    def unplaced(self, state, shardings, hosted):
        if jax.process_index() == 1 and hosted and not failed:
            failed.append("restored")
            raise RuntimeError("live weights this rank cannot put back on its devices")
        return restored(self, state, shardings, hosted)

    evaluation.Evaluator.restored = unplaced
    return stopped(lambda: hosted_fit(args))


MODES = {"bounded_validation": bounded_validation, "survived_validation": survived_validation,
         "evicted_validation": evicted_validation, "finished_validation": finished_validation,
         "begun_validation": begun_validation, "interrupted_validation": interrupted_validation,
         "interrupted_early_validation": interrupted_early_validation,
         "unrestored_validation": unrestored_validation}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--name", default="worker")
    parser.add_argument("--tokens", help="the committed token store the run trains on")
    parser.add_argument("--held-tokens", help="the committed token store it validates on")
    parser.add_argument("--seq-len", type=int, default=4)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
