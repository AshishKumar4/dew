"""Only a verified lowering on the intended devices may load a kept executable."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.mesh(devices=2)
def test_a_program_kept_for_one_device_runs_on_no_other(tmp_path):
    """Verify a matching device loads the file and a second device builds its own program."""
    from dew.nn.kernels.options import owned_program
    from dew.telemetry.compiles import Costs
    from dew.training.ahead import keeping, kept

    first, second = jax.devices()[:2]
    values = jnp.arange(12, dtype=jnp.float32)
    with keeping() as programs:
        np.asarray(owned_program(lambda held: held * 3)(jax.device_put(values, first)))
    programs.save(tmp_path / "kept.programs")
    with kept(tmp_path / "kept.programs"):
        for device in (first, second):
            costs = Costs()
            with costs:
                answer = owned_program(lambda held: held * 3)(jax.device_put(values, device))
            assert answer.devices() == {device}
            np.testing.assert_array_equal(np.asarray(answer), np.asarray(values) * 3)
            assert costs.totals["verified_seconds"] > 0
            assert (costs.totals["deserialized_seconds"] > 0) == (device == first)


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

