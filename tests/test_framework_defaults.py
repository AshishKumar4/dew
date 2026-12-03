"""Where Dew departs from JAX's, Optax's or a library's default, the user's own setting holds and the
departure has an off switch (row 2506): a run's decay spares biases and vectors unless told not to, a
group following its config; a user's persistent-cache thresholds and tokenizer parallelism stay theirs."""


import jax


def test_a_users_persistent_cache_thresholds_stay_theirs(tmp_path, monkeypatch):
    """A cache Dew enables caches every program, unless the user named JAX's thresholds
    (JAX_PERSISTENT_CACHE_MIN_*), which it leaves as they are."""
    from dew._cache import enable_compilation_cache

    sizes = jax.config.jax_persistent_cache_min_entry_size_bytes
    seconds = jax.config.jax_persistent_cache_min_compile_time_secs
    directory = jax.config.jax_compilation_cache_dir
    try:
        monkeypatch.setenv("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "4096")
        monkeypatch.setenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "2.5")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 4096)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.5)
        enable_compilation_cache(str(tmp_path / "named"))
        assert (jax.config.jax_persistent_cache_min_entry_size_bytes,
                jax.config.jax_persistent_cache_min_compile_time_secs) == (4096, 2.5)
        monkeypatch.delenv("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES")
        monkeypatch.delenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS")
        enable_compilation_cache(str(tmp_path / "unnamed"))
        assert (jax.config.jax_persistent_cache_min_entry_size_bytes,
                jax.config.jax_persistent_cache_min_compile_time_secs) == (-1, 0.0)
    finally:
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", sizes)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", seconds)
        # The suite's cache again, which the directories named here would otherwise leave this process
        # compiling into.
        if directory:
            enable_compilation_cache(directory)
