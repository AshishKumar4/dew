"""A run of a small language model that keeps its step for its next process (`test_kept_steps`), alone or as
one process of a pool."""

import threading
import time
from types import SimpleNamespace
from unittest import mock

import jax
import numpy as np
import optax
from jax._src.lru_cache import LRUCache
from process_support import serve_mode, worker_parser

from dew._coordination import PeerFailure
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory, Phase, Steps, phases
from dew.data.compile import compile
from dew.distributed.placement import Layout
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.lm import LMObjective
from dew.telemetry.compiles import Compiles
from dew.training import DiLoCo, MeshSpec, Trainer, TrainerAdvanced


def mode_run(args) -> dict:
    """Train to `args.steps` over a device of each process, each with `args.room` bytes free, resuming what
    `args.run_dir` holds: the programs this process traced, those its compiles missed in the cache, the plan
    it took and the candidates it says it judged. `args.phased`, over two phases of data, its middle layer
    running one pass in the first (two steps) and two in the second; `args.diloco`, over two groups of a
    device each, which meet every two updates. With `args.failing`, the last process cannot `get` the steps
    the cache holds, or the first `replace` one in it, the run asked for its best model, and what each process
    raised is its report; with `first`, the first step's write alone fails and the next takes seconds, and the
    report counts those begun and those ended by the time the run raised. `args.sorted`, its feed-forward
    layers sparse, whose routing sorts each step's tokens by expert; `args.slow_keep`, its step packaged off
    the step's thread only once a step ran."""
    # Read once this process joined its pool, which must be before it reads its devices, as that module does.
    from test_plan import LIMIT, windows

    from dew.nn.backbones.decoder_block import Mixture
    from dew.training import kept_steps

    jax.Device.memory_stats = lambda device: {"bytes_limit": LIMIT, "bytes_in_use": LIMIT - args.room}
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=4, num_heads=1, mlp_features=16,
                              max_seq_len=32, loop=Loop(2, layers=(1, 2)) if args.phased else None,
                              mixture=Mixture(experts=4, top_k=2) if args.sorted else None)
    if args.slow_keep:
        # A packaging off the step's thread waits for the step it packages to have run, as a writer slower
        # than the first step does: it takes the executable after the step's sort ran. Bounded so a test that
        # waits on it fails rather than hangs.
        from dew import communicators

        # Each executable's first run, one event of it both sides share under one lock: a step that ran
        # before its packaging asked for it is seen as run.
        runs: dict[int, tuple[object, threading.Event]] = {}
        lock = threading.Lock()
        called, packaged = communicators.called, kept_steps.packaged

        def run_of(executable) -> threading.Event:
            with lock:
                return runs.setdefault(id(executable), (executable, threading.Event()))[1]

        def ran(executable, call):
            out = jax.block_until_ready(called(executable, call))
            run_of(executable).set()
            return out

        def late(step, *given, **named):
            if threading.current_thread() is not threading.main_thread():
                assert run_of(step).wait(timeout=120), "the step a packaging waits on never ran"
            return packaged(step, *given, **named)

        communicators.called, kept_steps.packaged = ran, late
    trainer = Trainer(
        LMObjective(model, seq_len=32), optax.adam(args.rate), key=jax.random.key(0),
        accumulation=args.accumulation, mesh=MeshSpec(diloco=2) if args.diloco else MeshSpec(),
        advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                 diloco=DiLoCo(every=2) if args.diloco else None,
                                 phase_passes=(1, 2) if args.phased else None),
        checkpoints=Checkpoints(args.run_dir))
    rows = Memory([{"text": np.full(33, row, np.int32)} for row in range(16)]).repeat().batch(4)
    data = (compile(phases(Phase(rows, Steps(2)), Phase(rows)), read="indexed", loading=Loading(workers=0))
            if args.phased else windows(SimpleNamespace(train=args.train, val=args.val), seq_len=32))
    if args.failing == "first":
        replace, begun, ended = LRUCache.replace, [], []

        def late(cache, key, *written):
            if key.startswith("dew-step-"):
                begun.append(key)
                if len(begun) == 1:
                    raise OSError("the cache's disk is gone")
                time.sleep(5)
            replace(cache, key, *written)
            ended.append(key)

        with mock.patch.object(LRUCache, "replace", late):
            try:
                trainer.fit(data, steps=args.steps, log_every=100)
            except OSError as failure:
                return {"raised": type(failure).__name__, "begun": len(begun),
                        "ended": sum(key.startswith("dew-step-") for key in ended)}
    if args.failing:
        held = getattr(LRUCache, args.failing)
        failing = 0 if args.failing == "replace" else jax.process_count() - 1

        def gone(cache, key, *written):
            if key.startswith("dew-step-") and jax.process_index() == failing:
                raise OSError("the cache's disk is gone")
            return held(cache, key, *written)

        with mock.patch.object(LRUCache, args.failing, gone):
            try:
                trainer.fit(data, steps=args.steps, log_every=100, eval_every=2, checkpoint_every=2,
                            restore_best=True)
            except (OSError, PeerFailure) as failure:
                return {"raised": type(failure).__name__}
    with Compiles(None) as heard:
        trainer.fit(data, steps=args.steps, log_every=100, checkpoint_every=2)
    return {"traced": sorted({each.called for each in heard.programs if each.kind == "traced"}),
            "missed": sorted({each.called for each in heard.programs if each.cache == "missed"}),
            "headroom": trainer.plan["probes"][0]["headroom"],
            "probes": [[probe["split"], probe["remat"], probe["fits"]] for probe in trainer.plan["probes"]],
            "plan": [trainer.plan["split"], trainer.plan["remat"]]}


MODES = {"run": mode_run}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    for name in ("--run-dir", "--train", "--val"):
        parser.add_argument(name, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--room", type=int, required=True)
    parser.add_argument("--accumulation", type=int, required=True)
    parser.add_argument("--phased", action="store_true")
    parser.add_argument("--diloco", action="store_true")
    parser.add_argument("--failing", choices=("get", "replace", "first"))
    parser.add_argument("--sorted", action="store_true")
    parser.add_argument("--slow-keep", action="store_true")
    serve_mode(MODES, parser.parse_args())
