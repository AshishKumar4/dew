"""Workers for the rounds of agreement a pool's fit runs beside its reads (`dew.training._fit.FitRun.agrees`):
each process a rank of the same fits.

dew is imported inside the mode, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

import numpy as np
from process_support import serve_mode, worker_parser


def streams(args) -> dict:
    """What each of two threads of a rank hears in `--steps` agreements, the main thread's and one agreeing
    apart (`agreeing_apart`) beside it, the threads meeting their rounds in the other order on each rank:
    rank 0's main thread waits until the other waits at a round, and rank 1's other until the main one
    does or, where its peer was there first and its wait too short to see, has met it."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import jax

    from dew import _coordination

    rank, main = jax.process_index(), threading.get_ident()

    def met(thread: int, done=lambda: False) -> None:
        while thread not in _coordination._waiting and not done():
            time.sleep(0.001)

    heard: dict[str, list] = {"main": [], "beside": []}

    def apart(step: int) -> list:
        if rank == 1:
            met(main, lambda: len(heard["main"]) > step)
        with _coordination.agreeing_apart("beside"):
            return _coordination.from_every_process(["beside", rank, step])

    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(threading.get_ident).result()
        for step in range(args.steps):
            held = pool.submit(apart, step)
            if rank == 0:
                met(other, held.done)
            heard["main"].append(_coordination.from_every_process(["main", rank, step]))
            heard["beside"].append(held.result())
    return heard


def collective_admission(args) -> dict:
    """Admit real two-process collective compiles through `compiling.attempts` and `compiling.xla_compiled`
    when the two ranks supply differing local `LIMIT_EXIT` options."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew import _coordination
    from dew.nn.kernels import compiling
    from dew.training.memory import LIMIT_EXIT

    del args
    rank = jax.process_index()
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    sharding = NamedSharding(mesh, PartitionSpec("data"))
    shape = jax.ShapeDtypeStruct((len(jax.devices()), 4), jnp.float32, sharding=sharding)
    low_a = jax.jit(lambda x: x * 2.0 + 1.0).lower(shape)
    low_b = jax.jit(lambda x: jnp.sin(x) + 3.0).lower(shape)
    peers = compiling._peer_processes(low_a)
    assert len(peers) == 2, peers
    opts = {LIMIT_EXIT: (10 - rank) << 30}
    from dew.nn.kernels import admission

    tag_a = compiling._collective_tag(low_a, peers)
    stream_a = admission._collective_admit_stream((0, "", tag_a))
    tag_b = compiling._collective_tag(low_b, peers)
    stream_b = admission._collective_admit_stream((0, "", tag_b))
    settled = compiling.attempts([(low_a, opts)])
    assert len(settled) == 1 and settled[0].executable is not None and settled[0].error is None
    assert compiling.xla_compiled(low_b, opts) is not None
    rounds_a = next(_coordination._agreements[stream_a])
    rounds_b = next(_coordination._agreements[stream_b])

    # One-rank setup failure inside pooled `compiled_behind`: rank 0's context fails while rank 1's succeeds;
    # both ranks agree on setup before entering `compiling()`, waking both callers with zero hang.
    import contextlib

    from dew.inference.engine import compiled_behind, stream_behind

    class _Rank0SetupBoom(RuntimeError):
        pass

    class _FailOnRank0:
        def __enter__(self):
            raise _Rank0SetupBoom("rank 0 entry failure")

        def __exit__(self, *_exc) -> bool:
            return False

    compiled_ran = [False]

    def behind_compile():
        compiled_ran[0] = True
        return compiling.xla_compiled(low_a, opts)

    fail_stream = stream_behind("setup-fail", peers)
    fail_thread, fail_future = compiled_behind(
        _FailOnRank0 if rank == 0 else contextlib.nullcontext, behind_compile,
        name="pooled-setup-fail", stream=fail_stream, collective=True)
    fail_thread.join(30)
    assert not fail_thread.is_alive() and fail_future.done()
    setup_fail_kind = ""
    try:
        fail_future.result(timeout=5)
    except BaseException as exc:
        setup_fail_kind = type(exc).__name__
    return {
        "option_key": compiling.option_key(low_a, opts),
        "tag_a": tag_a, "stream_a": stream_a, "rounds_a": rounds_a,
        "tag_b": tag_b, "stream_b": stream_b, "rounds_b": rounds_b,
        "setup_fail_kind": setup_fail_kind, "setup_fail_compiled": compiled_ran[0],
        "ok": True,
    }


MODES = {"streams": streams, "collective_admission": collective_admission}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--steps", type=int, default=4)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
