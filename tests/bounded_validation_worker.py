"""Workers for a pool whose held-out split holds a token past its model's table on one rank's share: each
process a rank of a fit that scores it every step.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from multiprocess_worker import token_data, token_trainer
from process_support import serve_mode, worker_parser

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
    - `preempted`, in a pool running JAX's preemption service: the third, that service's notice reached as it
      is dispatched, at the next point on both;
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
            # The notice reached once the third step is dispatched, at the next point both pass: a point of
            # the run's start (each candidate its search asks, its end) asks it too, so a count of points is
            # not one of steps.
            multihost_utils.reached_preemption_sync_point = lambda _: len(dispatched) >= 3
            try:
                report["preempted"] = ended(3)
            finally:
                multihost_utils.reached_preemption_sync_point = reached
        report["whole"] = ended()
        multihost_utils.sync_global_devices("every fit closed")
        return {"fits": report, "words": client.key_value_dir_get("dew/stop/")}
    finally:
        Trainer._run_step = stepping


MODES = {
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
