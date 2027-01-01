"""Dew's collecting contexts (`dew._cache.collecting`), the registry a held trace's key and collections
read."""

import contextlib

import pytest


def test_a_context_registered_while_the_collectors_are_read_leaves_each_read_whole():
    """A module registering its collecting context (`_cache.collecting`, on its first import) while another
    thread reads the collectors, here a context whose read registers one: a held trace's key
    (`collectors_key`), its stated collections (`collecting_as_stated`) and its collections apart
    (`collected_apart`) each read the contexts registered when they began, where a loop over the registry
    itself raised that it changed size (a compile-ahead test's choice context, `fusion.choice_context`)."""
    import contextvars

    from dew import _cache
    from dew.nn.kernels import options

    class Registering:
        """A collecting context holding a collection while the test reads, whose read registers another
        context (one collecting nothing), as an import in another thread does."""

        def __init__(self):
            self.held: list | None = []

        @property
        def value(self):
            if self.held is not None:
                named = f"registered-{len(_cache.COLLECTING)}"
                _cache.collecting(contextvars.ContextVar(named, default=None))
            return self.held

        @contextlib.contextmanager
        def __call__(self, value):
            yield

    registering = _cache.collecting(Registering())
    try:
        assert registering in _cache.collectors_key()
        assert options.trace_context(facts_apart=True, collecting_stated=True)
        with _cache.collected_apart() as found:
            pass
        assert [context for context, _ in found] == [registering], found
    finally:
        registering.held = None


def _check_joined_untuned_defers() -> None:
    """Joining a foreign reservation under `compiling.picks_read()` defers real `sm90` `Untuned` cleanly
    through `_defer_untuned`, both when the foreign owner settles `Untuned` and when `_joined` hits `Untuned`
    on a different-fact variant."""
    import contextvars
    import threading

    import jax
    import jax.numpy as jnp
    import kernel_compile as kc
    from jax.sharding import NamedSharding, PartitionSpec

    from dew import _facts
    from dew.nn.kernels import compiling, options
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import RIME_REWRITER_PASS, without_pass

    gpu_mesh = jax.sharding.Mesh(compile_only_gpus("sm90", 1), ("x",))
    gpu_sharding = NamedSharding(gpu_mesh, PartitionSpec())
    lhs = jax.ShapeDtypeStruct((1000, 1016), jnp.bfloat16, sharding=gpu_sharding)
    rhs = jax.ShapeDtypeStruct((1016, 1032), jnp.bfloat16, sharding=gpu_sharding)
    use_matmul: contextvars.ContextVar[bool] = contextvars.ContextVar("test_join_untuned", default=True)

    @_facts.traced_fact
    def read_use_matmul() -> bool:
        return use_matmul.get()

    prog = options.owned_program(
        lambda a, b: (jnp.matmul(a, b) if read_use_matmul()
                      else a.astype(jnp.float32) + b[:a.shape[0], :a.shape[1]].astype(jnp.float32)),
        step=without_pass(None, RIME_REWRITER_PASS),
    )
    for owner_mm, joiner_mm in ((True, True), (False, True)):
        prog.released()
        owner_r, joiner_q = threading.Event(), threading.Event()
        owner_errs: list[BaseException] = []

        def _owner(flag=owner_mm, ev_r=owner_r, ev_q=joiner_q, errs=owner_errs):
            tok = use_matmul.set(flag)
            try:
                with (kc.compiling_for("sm90", gpu_mesh), compiling.for_devices(),
                      compiling.picks_read(), options.collecting(), options.compiled_together()):
                    prog(lhs, rhs)
                    ev_r.set()
                    assert ev_q.wait(timeout=30.0)
            except BaseException as exc:
                errs.append(exc)
            finally:
                use_matmul.reset(tok)

        t = threading.Thread(target=contextvars.copy_context().run, args=(_owner,), daemon=True)
        t.start()
        try:
            assert owner_r.wait(timeout=30.0)
            tok = use_matmul.set(joiner_mm)
            try:
                with (kc.compiling_for("sm90", gpu_mesh), compiling.for_devices(),
                      compiling.picks_read() as joiner_deferred,
                      options.collecting(), options.compiled_together()):
                    prog(lhs, rhs)
                    joiner_q.set()
            finally:
                use_matmul.reset(tok)
            t.join(timeout=60.0)
        finally:
            joiner_q.set()
            t.join(timeout=5.0)
        assert not owner_errs, (owner_mm, joiner_mm, owner_errs)
        assert joiner_deferred == [prog.called], (owner_mm, joiner_mm, joiner_deferred)


def test_joined_foreign_reservation_with_different_routing_facts_publishes_to_collected():
    """Row 21297: when a joining batch inside `options.collecting()` traces different routing facts from a
    foreign `compiled_together()` reservation and compiles (or loads ahead) via `_joined`, that executable is
    published into the passed `collected` set through the same collection path, and `Untuned` on either
    foreign or joined compiles defers cleanly under `compiling.picks_read()`."""
    import contextvars
    import threading

    import jax.numpy as jnp
    import numpy as np

    from dew import _facts
    from dew.nn.kernels import options

    scale_var: contextvars.ContextVar[float] = contextvars.ContextVar("joined_scale_fact", default=1.0)
    owner_reserved = threading.Event()
    joiner_queued = threading.Event()

    @_facts.traced_fact
    def read_scale() -> float:
        return scale_var.get()

    @options.program
    def scaled(x):
        return x * jnp.asarray(read_scale(), x.dtype)

    x_in = jnp.ones((4,), jnp.float32)
    errors: list[Exception] = []
    owner_collected_box: list[options._Collection] = []

    def owner_thread():
        token = scale_var.set(1.0)
        try:
            with options.collecting() as owner_collected, options.compiled_together():
                owner_collected_box.append(owner_collected)
                scaled(x_in)
                owner_reserved.set()
                assert joiner_queued.wait(timeout=30.0)
        except Exception as exc:
            errors.append(exc)
        finally:
            scale_var.reset(token)

    owner_ctx = contextvars.copy_context()
    worker = threading.Thread(target=owner_ctx.run, args=(owner_thread,), daemon=True)
    worker.start()
    try:
        assert owner_reserved.wait(timeout=30.0)
        token = scale_var.set(2.0)
        try:
            with options.collecting() as collected, options.compiled_together():
                scaled(x_in)
                joiner_queued.set()
        finally:
            scale_var.reset(token)
        worker.join(timeout=30.0)
    finally:
        joiner_queued.set()
        worker.join(timeout=5.0)

    assert not errors, errors
    assert len(owner_collected_box) == 1 and len(owner_collected_box[0]) == 1
    assert len(collected) == 1 and len(collected.live) == 1, (collected, collected.live)
    owner_exe = next(iter(owner_collected_box[0].values()))
    joiner_exe = next(iter(collected.values()))
    assert owner_exe is not joiner_exe
    np.testing.assert_array_equal(np.asarray(owner_exe(x_in)), np.full((4,), 1.0, np.float32))
    np.testing.assert_array_equal(np.asarray(joiner_exe(x_in)), np.full((4,), 2.0, np.float32))

    # Also verify `_joined` publishes directly into an explicit `collected` even when `_COLLECTED` is unset
    # (e.g. an AOT load or explicit collector pass where `_compiled_digested` does not touch `_COLLECTED`).
    token = scale_var.set(3.0)
    try:
        traced, refused, reads = scaled._snapshot_trace((x_in,), {})
        lowered = traced.lower()
        shapes = options._Shapes(scaled._keyed((x_in,), {}, options._abstract_signature)[0], collected=True)
        explicit_collected = options._Collection()
        exe3 = scaled._joined(shapes, None, (lowered, refused, reads, None), (x_in,), {}, explicit_collected)
    finally:
        scale_var.reset(token)
    assert len(explicit_collected.live) == 1 and id(exe3) in explicit_collected.live, explicit_collected.live
    np.testing.assert_array_equal(np.asarray(exe3(x_in)), np.full((4,), 3.0, np.float32))
    _check_joined_untuned_defers()


@pytest.mark.parametrize("answers", [(1, True), ((1,), (True,))], ids=["scalars", "tuples"])
def test_a_programs_fact_reading_an_equal_value_of_another_type_compiles_it_again(answers):
    """A program reading a traced fact (`_facts.traced_fact`), the fact reading `1`, then `True`, an equal
    value of another type, then each again (or tuples holding them): one executable for each type, each
    computing with its own fact's (an int32 and a bool; row 21717), and a fact answering as it did again
    reusing the one it made, tracing none: collected (`options.collecting`), called, under an eager
    transformation, or warmed for both in one `options.compiled_together` block and again in another, and a
    block asking a cold answer, then a warm one, lowering the cold alone (row 21770)."""
    import jax
    import jax.numpy as jnp

    from dew import _facts
    from dew.nn.kernels import options
    from dew.telemetry import compiles

    first, other = answers
    state: list[object] = [first]
    traces: list[object] = []

    @_facts.traced_fact
    def probe_fact():
        return state[0]

    def program():
        @options.program
        def read(x):
            traces.append(state[0])
            return x, jnp.asarray(probe_fact())

        return read

    def answered_by(call, values=(first, other, first, other)) -> list[int]:
        answered, traced = [], []
        for value in values:
            state[0] = value
            answered.append(str(call(x_in)[1].dtype))
            traced.append(len(traces))
        assert answered == ["int32" if value is first else "bool" for value in values], (answered, traced)
        return traced

    x_in = jnp.ones((2,), jnp.float32)
    read = program()
    with options.collecting() as collected:
        traced = answered_by(read)
    # Each answer's first call traces its program; its second, answering as it did, traces none.
    assert traced[1] == traced[3], traced
    # One executable for each type, none compiled again as the fact answers as it did.
    assert len(collected) == 2 and len(collected.live) == 2, (collected, collected.live)
    assert [str(executable(x_in)[1].dtype) for executable in collected.values()] == ["int32", "bool"]
    called = []
    for value in (first, other, first, other):
        state[0] = value
        called.append(read.executable(x_in))
    assert called[2] is called[0] and called[3] is called[1] and called[1] is not called[0], called
    traced = answered_by(jax.vmap(read))
    assert traced[1] == traced[3], traced
    warmed, late = program(), program()
    with options.compiled_together():
        answered_by(warmed, (first, other))
    answered_by(late, (first,))
    with compiles.Ledger(None) as heard:
        with options.compiled_together():
            answered_by(warmed, (first,))
        answered_by(warmed)
        with options.compiled_together():
            answered_by(late, (other, first))
    # Both warmed in one block are kept: another block or a call answering as either did lowers neither, and
    # of a block's cold answer and warm one the cold alone is lowered.
    assert [program.kind for program in heard.programs].count("lowered") == 1, heard.programs
