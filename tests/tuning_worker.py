"""One process of a pool, two of whose threads tune a program each at once, driven by tests/test_tuning.py."""

from process_support import serve_mode, worker_parser


def beside(args) -> dict:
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

    import jax
    import tokamax
    from kernel_compile import lowered_for
    from test_tuning import launched, operands, step

    from dew import _cache, _coordination
    from dew.nn.kernels import generation, options, tuning, tuning_run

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

    def second_thread() -> None:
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
        held = pool.submit(contextvars.copy_context().run, second_thread)
        try:
            if rank == 0:
                lowering.wait()
            tuned("main", first)
        finally:
            counted.set()
        held.result()
    return {name: [launched(trace.jaxpr) for trace in kept] for name, kept in traces.items()}


MODES = {"beside": beside}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--rows", required=True, help="the two programs' token counts, comma-separated")
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
