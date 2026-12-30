"""Dew's collecting contexts (`dew._cache.collecting`), the registry a held trace's key and collections
read."""

import contextlib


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


def test_joined_foreign_reservation_with_different_routing_facts_publishes_to_collected(monkeypatch):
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

    # Joining a foreign reservation under `compiling.picks_read()` must defer `Untuned` cleanly through the
    # shared deferral path both when the foreign owner settles `Untuned` and when `_joined` hits `Untuned`
    # on a different-fact variant.
    from dew.nn.kernels import compiling

    untuned_var: contextvars.ContextVar[float] = contextvars.ContextVar("test_join_untuned", default=1.0)

    @_facts.traced_fact
    def read_untuned() -> float:
        return untuned_var.get()

    @options.program
    def untuned_prog(x):
        return x * jnp.asarray(read_untuned(), x.dtype)

    real_compiled = compiling.compiled
    raise_on = [1.0, 2.0]

    def fake_compiled(lowered, opts=None, **kw):
        if read_untuned() in raise_on:
            raise compiling.Untuned(lowered)
        return real_compiled(lowered, opts, **kw)

    monkeypatch.setattr(compiling, "compiled", fake_compiled)
    for owner_val, joiner_val, fail_vals in ((1.0, 1.0, [1.0]), (1.0, 2.0, [2.0])):
        raise_on[:] = fail_vals
        untuned_prog._kept.clear()
        untuned_prog._compiles.clear()
        owner_r, joiner_q = threading.Event(), threading.Event()
        owner_errs: list[BaseException] = []
        owner_deferred: list[list[str]] = []

        def _owner(val=owner_val, ev_r=owner_r, ev_q=joiner_q, errs=owner_errs, defs=owner_deferred):
            tok = untuned_var.set(val)
            try:
                with compiling.picks_read() as d_own, options.collecting(), options.compiled_together():
                    defs.append(d_own)
                    untuned_prog(x_in)
                    ev_r.set()
                    assert ev_q.wait(timeout=30.0)
            except BaseException as exc:
                errs.append(exc)
            finally:
                untuned_var.reset(tok)

        t = threading.Thread(target=contextvars.copy_context().run, args=(_owner,), daemon=True)
        t.start()
        try:
            assert owner_r.wait(timeout=30.0)
            tok = untuned_var.set(joiner_val)
            try:
                with compiling.picks_read() as joiner_deferred, options.collecting(), options.compiled_together():
                    untuned_prog(x_in)
                    joiner_q.set()
            finally:
                untuned_var.reset(tok)
            t.join(timeout=30.0)
        finally:
            joiner_q.set()
            t.join(timeout=5.0)
        assert not owner_errs, (owner_val, joiner_val, owner_errs)
        assert joiner_deferred == [untuned_prog.called], (owner_val, joiner_val, joiner_deferred)
