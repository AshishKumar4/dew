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


def test_facts_repeat_read_type_invalidation_and_captured_states_parity():
    """0-arg `@_facts.traced_fact` records canonical 2-tuple `(name, ((), ()))` keys matching `_key`,
    distinguishes equal-value distinct types (`1` vs `True`) on repeat reads, and `_cache.captured()` matches
    `_cache.carried()` minus `ADMITTED_STATES` while recording non-admitted `FACT_STATES`."""
    from dew import _cache, _facts

    state: list[object] = [1]

    @_facts.traced_fact
    def probe_fact():
        return state[0]

    name = f"{probe_fact.__module__}.{probe_fact.__qualname__}"
    expected_key = _facts._key(name, (), {})
    with _facts.recording() as reads:
        assert probe_fact() == 1
        assert probe_fact() == 1
        assert expected_key in reads and reads[expected_key][1] == 1 and type(reads[expected_key][1]) is int
        state[0] = True
        assert probe_fact() is True
        assert reads[expected_key][1] is True and type(reads[expected_key][1]) is bool
        assert _facts.still(reads)
        state[0] = 2
        assert not _facts.still(reads)

    with _facts.recording() as cap_reads:
        cap = _cache.captured()
        whole = _cache.carried()
    admitted = {_cache.STATE_LABELS[at] for at in _cache.ADMITTED_STATES}
    expected_states = tuple((k, v) for k, v in whole.states if k not in admitted)
    assert cap.states == expected_states and cap.axes == whole.axes
    recorded_labels = {key[1][0][0] for key in cap_reads
                       if isinstance(key, tuple) and key[0].endswith(".context_value")}
    want_labels = {_cache.STATE_LABELS[at] for at in _cache.FACT_STATES if at not in _cache.ADMITTED_STATES}
    assert want_labels <= recorded_labels, (want_labels - recorded_labels)

    # Adding an admitted state invalidates `_captured_parts()` cleanly without mutating `_CONTEXTS`.
    extra_at = next(iter(_cache.FACT_STATES - _cache.ADMITTED_STATES))
    extra_label = _cache.STATE_LABELS[extra_at]
    assert any(k == extra_label for k, _ in cap.states)
    _cache.ADMITTED_STATES.add(extra_at)
    try:
        cap2 = _cache.captured()
        assert all(k != extra_label for k, _ in cap2.states)
    finally:
        _cache.ADMITTED_STATES.discard(extra_at)
    assert any(k == extra_label for k, _ in _cache.captured().states)
