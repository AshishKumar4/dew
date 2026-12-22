"""One process of a pool tuning a program, driven by tests/test_tuning.py."""

from process_support import serve_mode, worker_parser


def program(rows: int):
    """The step at `rows` tokens, called on its operands."""
    from test_tuning import operands, step

    return lambda: step()(*operands(rows))


def picked_alone(rows: int) -> None:
    """Keep in this process alone a pick for each launch of the step at `rows` tokens, another config than the
    one the launch takes with none, its count of tunes moved as a settlement moves it."""
    import tokamax
    from kernel_compile import lowered_for

    from dew import _cache
    from dew.nn.kernels import tuning, tuning_run

    with tuning.reading(), tuning.seen() as found:
        lowered_for(program(rows), (), "sm80")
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
    _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)


def moved(args) -> list:
    """The launches of each lowering of the step at `--rows` tokens, tuned over the pool where process 0 alone
    holds a pick for them and its count of tunes (`KERNEL_TUNES`) moves as it lowers to that pick: another
    thread's settlement, reaching this process before its peer."""
    import jax
    from kernel_compile import lowered_for
    from test_tuning import launched

    from dew import _cache, _coordination
    from dew.nn.kernels import generation, tuning_run

    _coordination.agreement_patience(60)
    first, traces = jax.process_index() == 0, []

    def lower():
        if first and len(traces) == 1:
            _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
        return lowered_for(program(args.rows), (), "sm80", kept=traces)

    with generation.assumed("sm80"):
        if first:
            picked_alone(args.rows)
        tuning_run.tune(lower)
    return [launched(trace.jaxpr) for trace in traces]


MODES = {"moved": moved}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--rows", type=int, required=True, help="the step's token count")
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
