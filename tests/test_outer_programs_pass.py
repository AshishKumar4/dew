"""The programs a user's path compiles at Dew's compile point (`dew.nn.kernels.options.OuterProgram`) are read
by the algebra pass (docs/design/algebra.md §2, row 6137): a host-master step's phases, an evaluation, a
text generation and an RL rollout each compile their programs there (`options.keeping`), each recording its
pass as it traces (`records.passes`, each path's window apart), and none with the pass switched off
(`algebra.passes(on=False)`)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import decoder

from dew import algebra
from dew.algebra import records
from dew.inference import TextGeneration
from dew.nn.kernels import generation, options
from dew.nn.kernels.templates import refusals
from dew.objectives.rl import GRPOObjective, RolloutScheduler
from dew.sampling.text import Sampling
from dew.training import Trainer


def _read_by_pass(run, *args, **kwargs):
    names = []
    before = len(records.passes())
    # Each traced here (`generation.routes`), whichever an earlier process kept (`dew.nn.kernels.restarts`).
    with generation.routes(), options.keeping(lambda program, *_: names.append(program.called)):
        run(*args, **kwargs)
    passes = len(records.passes()) - before
    assert names and passes >= len(names), (passes, names)


@refusals.scope()
def test_a_text_generation_and_an_rl_rollout_are_read_by_the_pass_unless_it_is_off():
    """A generation's programs, then a policy's sampled rollout over prompts; the same generation under
    another key traced with the pass off records none."""
    model = decoder()
    objective = GRPOObjective(model, seq_len=7)
    params = nn.unbox(objective.init(jax.random.key(0)))
    sampling = Sampling(temperature=1.2, eos_token_ids=(3, 7), pad_token_id=12)
    # The init's own program is read by the pass (`Objective.init`, one program outside a trace): what the
    # generation with the pass off records is counted from after it.
    drawn = len(records.passes())
    with algebra.passes(on=False):
        TextGeneration(model, params, sampling=sampling)([[1, 2, 3]], 3, key=0)
    assert len(records.passes()) == drawn
    generate = TextGeneration(model, params, sampling=sampling)
    _read_by_pass(generate, [[1, 2, 3]], 3, key=0)
    rollout = RolloutScheduler.sampled(objective, lambda text, record: float(len(text) % 3), groups=2,
                                       max_new_tokens=4, sampling=sampling)
    state = Trainer(objective, optax.sgd(.01), key=jax.random.key(1)).initial_state()
    prompts = {"prompt": np.array([[0, 0, 1, 2], [3, 4, 5, 6]], np.int32),
               "prompt_length": np.array([2, 4], np.int32),
               "data_source": np.array([[97], [98]], np.int32),
               "ground_truth": np.array([[49], [50]], np.int32),
               "extra_info": np.zeros((2, 1), np.int32)}
    _read_by_pass(rollout, state, prompts, jax.random.key(3), objective=objective)


def _results(program, argument):
    with options.compiled_together():
        warmed = program(argument)
    with options.collecting():
        prepared = program(argument)
    return warmed, prepared, options.compiled_output_shapes(program.executable(argument))


def test_a_program_returning_a_token_compiles_at_the_compile_point():
    program = options.owned_program(lambda x: (x + 1, jax.lax.create_token()))
    x = np.arange(4, dtype=np.float32)
    value, token = program(x)
    token.block_until_ready()
    np.testing.assert_array_equal(value, x + 1)
    for shape, abstract in _results(program, x):
        assert shape.shape == value.shape and abstract == jax.typeof(token)


@pytest.mark.parametrize("major_to_minor", [(0, 1), (1, 0)], ids=["row-major", "column-major"])
def test_a_pass_over_shapes_returns_each_result_in_the_layout_its_program_states(major_to_minor):
    """A warm-up must preserve the weak scalar and explicit device layout that the next call sees."""
    from jax.experimental.layout import Format, Layout

    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    placement = Format(Layout(major_to_minor), sharding)
    project = options.jit(lambda x: jnp.broadcast_to(x, (8, 128)), out_shardings=placement)
    scalar = jax.device_put(jnp.asarray(1.), sharding)
    stated = jax.ShapeDtypeStruct((8, 128), scalar.dtype, sharding=placement, weak_type=True)
    for returned in (*_results(project, scalar), project(scalar)):
        assert options.abstract_signature(returned) == options.abstract_signature(stated), returned
