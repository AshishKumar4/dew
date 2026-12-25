"""Only a verified lowering on the intended devices may load a kept executable."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.mesh(devices=2)
def test_a_program_kept_for_one_device_runs_on_no_other(tmp_path):
    """Verify a matching device loads kept single- and multi-output programs via native
    `PlacedProgramKey` bindings while a second device or reordered device tuple builds its own."""
    import dataclasses
    import pickle

    from dew.nn.kernels.options import owned_program, placed, program_digest
    from dew.telemetry.compiles import Costs
    from dew.training.ahead import _BINDING_VERSION, AheadPrograms, keeping, kept

    # Multi-output lowerings carry distinct ordered `global_out_aval.<idx>` keys and never collide.
    probe = jnp.ones(4, dtype=jnp.float32)
    multi_a = program_digest(jax.jit(lambda x: (x, x.astype(jnp.float16))).lower(probe))
    multi_b = program_digest(jax.jit(lambda x: (x.astype(jnp.float16), x)).lower(probe))
    assert len(multi_a) == 64 and multi_a != multi_b
    assert placed(multi_a, (0, 1)) != placed(multi_a, (1, 0))

    first, second = jax.devices()[:2]
    values = jnp.arange(12, dtype=jnp.float32)
    with keeping() as programs:
        np.asarray(owned_program(lambda held: held * 3)(jax.device_put(values, first)))
        out_a, out_b = owned_program(lambda held: (held * 3, held + 1))(jax.device_put(values, first))
        np.asarray(out_a), np.asarray(out_b)
    saved = programs.save(tmp_path / "kept.programs")
    assert saved.kept is not None and len(saved.kept) == 2
    assert saved.kept_binding_version == _BINDING_VERSION
    assert all("@" not in key and len(key) == 64 for key in saved.kept)

    # Row 19163: pre-cutover keyed `keeping().save()` archives (missing `kept_binding_version`) and
    # version-mismatched keyed archives must fail loudly at `AheadPrograms.load`, while pre-cutover
    # named archives (`kept=None`) migrate cleanly.
    def _write_without_binding_version(obj: AheadPrograms, dest) -> None:
        raw = object.__new__(AheadPrograms)
        for field in dataclasses.fields(AheadPrograms):
            if field.name != "kept_binding_version":
                object.__setattr__(raw, field.name, getattr(obj, field.name))
        dest.write_bytes(pickle.dumps(raw, protocol=pickle.HIGHEST_PROTOCOL))

    legacy_kept = tmp_path / "legacy_kept.programs"
    _write_without_binding_version(saved, legacy_kept)
    with pytest.raises(ValueError):
        AheadPrograms.load(legacy_kept)

    wrong_ver = tmp_path / "wrong_ver.programs"
    dataclasses.replace(saved, kept_binding_version=99).save(wrong_ver)
    with pytest.raises(ValueError):
        AheadPrograms.load(wrong_ver)

    legacy_named = tmp_path / "legacy_named.programs"
    _write_without_binding_version(dataclasses.replace(saved, kept=None), legacy_named)
    migrated = AheadPrograms.load(legacy_named)
    assert migrated.kept is None and migrated.kept_binding_version is None

    with kept(tmp_path / "kept.programs"):
        for device in (first, second):
            costs = Costs()
            with costs:
                answer = owned_program(lambda held: held * 3)(jax.device_put(values, device))
                pair_a, pair_b = owned_program(lambda held: (held * 3, held + 1))(
                    jax.device_put(values, device)
                )
            assert answer.devices() == {device} and pair_a.devices() == {device}
            np.testing.assert_array_equal(np.asarray(answer), np.asarray(values) * 3)
            np.testing.assert_array_equal(np.asarray(pair_a), np.asarray(values) * 3)
            np.testing.assert_array_equal(np.asarray(pair_b), np.asarray(values) + 1)
            assert costs.totals["verified_seconds"] > 0
            assert (costs.totals["deserialized_seconds"] > 0) == (device == first)


def test_programs_kept_for_a_backend_this_process_lacks_compile_every_call(tmp_path):
    """A file kept for Rime's plugin, opened by a process without it, hands nothing: each call compiles
    and computes as it would without the file."""
    import dataclasses

    from dew.nn.kernels.options import owned_program
    from dew.telemetry.compiles import Costs
    from dew.training.ahead import keeping, kept

    values = jnp.arange(12, dtype=jnp.float32)
    with keeping() as programs:
        np.asarray(owned_program(lambda held: held * 3)(values))
    saved = programs.save(tmp_path / "kept.programs")
    rimes = dataclasses.replace(saved, target=dataclasses.replace(saved.target, compiler="rime", cpu=None))
    rimes.save(tmp_path / "rimes.programs")
    costs = Costs()
    with kept(tmp_path / "rimes.programs"), costs:
        answer = owned_program(lambda held: held * 3)(values)
    np.testing.assert_array_equal(np.asarray(answer), np.asarray(values) * 3)
    assert costs.totals["deserialized_seconds"] == 0


def test_two_lowerings_of_one_text_reading_other_arguments_or_typing_other_results_are_two_programs():
    """JAX prunes an argument a program never reads, so `x * 2` and `y * 2` of `(x, y)` lower to one text
    over one arguments' types, as do a weak-typed result (`1.0`) and a strong one (`jnp.float32(1.0)`):
    each pair is two programs to every match within a process (`program_key`) and across them
    (`program_digest`), so a block compiling programs once (`compiling.compiled_once`) hands each its own
    executable, which answers its own sum and its own type, never the other's."""
    from dew.nn.kernels.options import program_digest, program_key, text_digest
    from dew.nn.kernels.templates import compiling

    x, y = jnp.arange(4.0), jnp.arange(4.0) + 10.0
    pairs = [((jax.jit(lambda a, b: a * 2.0).lower(x, y), jax.jit(lambda a, b: b * 2.0).lower(x, y)), (x, y)),
             ((jax.jit(lambda: 1.0).lower(), jax.jit(lambda: jnp.float32(1.0)).lower()), ())]
    for (first, second), args in pairs:
        assert text_digest(first) == text_digest(second), "the texts differ: the premise fails"
        assert program_key(first) != program_key(second)
        assert program_digest(first) != program_digest(second)
        with compiling.compiled_once():
            compiling.xla_compiled(first, None)
            handed = compiling.xla_compiled(second, None)(*args)
        own = second.compile()(*args)
        np.testing.assert_array_equal(np.asarray(handed), np.asarray(own))
        assert jax.typeof(handed) == jax.typeof(own)


def test_two_traces_computing_one_host_table_are_one_program_and_another_tables_another():
    """A step computing a NumPy table as it traces holds it as a constant JAX hoists (`options.constants`),
    a new array each trace: two traces of it are one program within a process (`program_key`), so a
    relowered step takes the executable its first lowering compiled, while a table of other content is
    another program, which a block compiling programs once (`compiling.compiled_once`) compiles apart."""
    from dew.nn.kernels.options import constants, program_key
    from dew.nn.kernels.templates import compiling

    def step(x, scale):
        positions = np.arange(64, dtype=np.float32)[:, None] * np.arange(32, dtype=np.float32)[None, :]
        return x @ np.cos(positions / scale)

    x = jnp.ones((8, 64))
    first, again, other = (jax.jit(lambda a, scale=scale: step(a, scale)).lower(x) for scale in (64, 64, 32))
    assert [len(constants(each)) for each in (first, again, other)] == [1, 1, 1], "no table hoisted"
    assert program_key(first) == program_key(again)
    assert program_key(first) != program_key(other)
    with compiling.compiled_once():
        assert compiling.xla_compiled(again, None) is compiling.xla_compiled(first, None)
        handed = compiling.xla_compiled(other, None)(x)
    np.testing.assert_array_equal(np.asarray(handed), np.asarray(other.compile()(x)))


def test_two_lowerings_of_one_text_over_other_constants_are_two_programs():
    """A program closing over an array lowers it as a constant JAX hoists to an argument
    (`options.constants`), its text the same over any array of that shape and dtype: two such lowerings are
    two programs to every match within a process (`program_key`: a begun compile's lowering, the executables
    held across trainers), else one's executable runs with the other's constants, and a lowering over the
    same array keys as it does. A file holds such a program by its constants' content (`program_digest`), as
    its serialized executable holds them: a copy of the array digests alike, another array apart (rows 15469
    and 15470: a JEPA step and a diffusion sample over hoisted constants compile ahead)."""
    from dew.nn.kernels.options import constants, program_digest, program_key

    first, second = jnp.arange(4096.0), jnp.arange(4096.0) + 1.0
    lowered = [jax.jit(lambda values, held=held: values + held).lower(jnp.ones(4096))
               for held in (first, second, jnp.array(first, copy=True))]
    assert [len(constants(each)) for each in lowered] == [1, 1, 1], "no constant hoisted: the premise fails"
    assert program_key(lowered[0]) != program_key(lowered[1])
    again = jax.jit(lambda values: values + first).lower(jnp.ones(4096))
    assert program_key(again) == program_key(lowered[0])
    digests = [program_digest(each) for each in lowered]
    assert digests[0] != digests[1] and digests[0] == digests[2]

