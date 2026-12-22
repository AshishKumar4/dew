"""One process of a pool settling a step's kernel configs, driven by tests/test_tuning.py.

Each process keeps its picks in a store of its own, which starts as
`--picks`'s `process<index>.json` where the test wrote one and empty
otherwise. Every process tunes the same program, the step at each token count
of `--rows`, as on an sm80 GPU (`generation.assumed`), as a pool compiling one
program does, and records each launch of the program `tune` returns; or two
threads of each tune a program at once (`beside`).
"""

import os
from pathlib import Path

import jax
from kernel_compile import lowered_for
from process_support import serve_mode, worker_parser
from test_tuning import launched, operands, step

from dew import _cache
from dew._files import write_atomically
from dew.nn.kernels import generation, tuning_run


def mode_settle(args) -> list:
    jax.config.update("jax_compilation_cache_dir", str(args.cache / f"process{args.process_id}"))
    held = args.picks / f"process{args.process_id}.json"
    if held.exists():
        # The store of the GPU its launches are chosen for, an sm80's: the step is lowered for one.
        path = _cache.kernel_picks_path(generation.gpu_target("sm80").device_kind)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_atomically(path, held.read_text())
    rows = [int(count) for count in args.rows.split(",")]

    def program():
        return [step()(*operands(count)) for count in rows]

    # Lowered for an sm80 GPU as `tune` reads a step (its reach), the trace of its last lowering kept: the
    # configs each launch took once the pool settled them.
    traces: list = []
    with generation.assumed("sm80"):
        tuning_run.tune(lambda: lowered_for(program, (), "sm80", kept=traces))
    return launched(traces[-1].jaxpr)


def mode_beside(args) -> dict:
    """The launches of each lowering of two programs, the step at each of `--rows`' two token counts, tuned
    at once by the main thread and by one agreeing apart (`agreeing_apart`), as a server compiles a larger
    pool beside its steps, process 0 alone holding a pick for the main thread's. The main thread's settlement
    moves the process's count of tunes (`KERNEL_TUNES`) while process 0's second thread lowers, and on
    process 1 only once its second thread is done: the order in which a second thread reading that count
    lowered again on one rank alone."""
    import contextvars
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from unittest import mock

    import tokamax

    from dew import _coordination
    from dew.nn.kernels import options, tuning

    _coordination.agreement_patience(60)
    options.pallas_backends_imported()
    first, second = (int(count) for count in args.rows.split(","))
    rank, main = jax.process_index(), threading.get_ident()
    lowering, counted, done = threading.Event(), threading.Event(), threading.Event()
    traces: dict[str, list] = {"main": [], "beside": []}
    count = _cache.KERNEL_TUNES.set_global

    def counting(value: int) -> None:
        if threading.get_ident() != main:
            return count(value)
        if rank == 1:
            done.wait()
        count(value)
        counted.set()

    def tuned(name: str, rows: int, began=lambda: None) -> None:
        def lower():
            began()
            return lowered_for(lambda: step()(*operands(rows)), (), "sm80", kept=traces[name])

        with generation.assumed("sm80"):
            tuning_run.tune(lower)

    def began() -> None:
        if rank == 0:
            lowering.set()
            counted.wait()

    def beside() -> None:
        try:
            with _coordination.agreeing_apart("beside"):
                tuned("beside", second, began)
        finally:
            done.set()

    if rank == 0:
        with generation.assumed("sm80"), tuning.reading(), tuning.seen() as found:
            lowered_for(lambda: step()(*operands(first)), (), "sm80")
            for observed in found:
                own = tuning_run._effective(observed)
                timed = [tuning.Timings({config: tokamax.BenchmarkData(
                    compile_time_ms=0.0, lower_time_ms=0.0, metadata={}, evaluation_times_ms=(1.0,))})
                    for config in observed.keyed.autotuning_configs if config != own]
                pick = next((held for held in timed if tuning_run._usable(held, [observed])), None)
                if pick is not None:
                    identity, key = tuning_run._launch_key(observed.keyed)
                    kind = tuning_run._mesh_kind(observed.placed)
                    tuning._TIMINGS.setdefault((identity, kind), tuning._Picks())[key] = pick
    with mock.patch.object(_cache.KERNEL_TUNES, "set_global", counting), ThreadPoolExecutor(1) as pool:
        held = pool.submit(contextvars.copy_context().run, beside)
        try:
            if rank == 0:
                lowering.wait()
            tuned("main", first)
        finally:
            counted.set()
        held.result()
    return {name: [launched(trace.jaxpr) for trace in kept] for name, kept in traces.items()}


MODES = {"settle": mode_settle, "beside": mode_beside}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--cache", type=Path, required=True, help="each process's own cache's directory")
    parser.add_argument("--picks", type=Path, required=True, help="the stores processes start with")
    parser.add_argument("--rows", required=True, help="the step's token counts, comma-separated")
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
