"""Workers for a pool whose held-out split holds a token past its model's table on one rank's share: each
process a rank of a fit that scores it every step.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations


from multiprocess_worker import SHARDED, VOCAB, token_data, token_trainer
from process_support import serve_mode, worker_parser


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
    hosted = dataclasses.replace(SHARDED, host=("ema",))
    trainer = Trainer(LMObjective(model, args.seq_len, ema_decay=0.5), optax.sgd(0.1), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=1), layout=hosted)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return int(trainer.fit(data, steps=3, eval_every=1, log_every=1).step)


def scored_fit(args, steps: int = 3) -> int:
    """The step a fit of `steps` steps scoring every step ends at."""
    from dew.data.dataset import Loading

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len, checkpoints=None)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    return int(trainer.fit(data, steps=steps, eval_every=1, log_every=1).step)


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


MODES = {"survived_validation": survived_validation,
         "evicted_validation": evicted_validation,
         "interrupted_steps": interrupted_steps}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--name", default="worker")
    parser.add_argument("--tokens", help="the committed token store the run trains on")
    parser.add_argument("--held-tokens", help="the committed token store it validates on")
    parser.add_argument("--seq-len", type=int, default=4)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
