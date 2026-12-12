"""The programs a user's path compiles at Dew's compile point (`dew.nn.kernels.options.OuterProgram`) are read
by the algebra pass (docs/design/algebra.md §2, row 6137): a host-master step's phases, an evaluation, a
text generation and an RL rollout each compile their programs there (`options.keeping`), each recording its
pass as it traces (`report.passes`, each path's window apart), and none with the pass switched off
(`algebra.passes(on=False)`)."""

import jax
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import decoder

from dew import algebra
from dew.inference import TextGeneration
from dew.nn.kernels import options
from dew.nn.kernels.templates import report
from dew.objectives.rl import GRPOObjective, RolloutScheduler
from dew.sampling.text import Sampling
from dew.training import Trainer


@pytest.fixture
def passed():
    """The passes the algebra pass records within the test (`report.passes`), apart from the process's."""
    with report.refusals():
        yield report.passes


def compiled_in(passed, run) -> tuple[list[str], int]:
    """The programs `run` compiles at Dew's compile point (`options.keeping`), by their functions' names,
    and the passes it records, its own window of the test's: each compile traces its program once, through
    the pass, so a path records at least a pass a program."""
    names: list[str] = []
    before = len(passed())
    with options.keeping(lambda program, *heard: names.append(program.called)):
        run()
    return names, len(passed()) - before


def test_a_text_generation_and_an_rl_rollout_are_read_by_the_pass_unless_it_is_off(passed):
    """A generation's programs, then a policy's sampled rollout over prompts; the same generation under
    another key traced with the pass off records none."""
    model = decoder()
    objective = GRPOObjective(model, seq_len=7)
    params = nn.unbox(objective.init(jax.random.key(0)))
    sampling = Sampling(temperature=1.2, eos_token_ids=(3, 7), pad_token_id=12)
    # The init's own program is read by the pass (`Objective.init`, one program outside a trace): what the
    # generation with the pass off records is counted from after it.
    drawn = len(passed())
    with algebra.passes(on=False):
        TextGeneration(model, params, sampling=sampling)([[1, 2, 3]], 3, key=0)
    assert len(passed()) == drawn
    generate = TextGeneration(model, params, sampling=sampling)
    names, passes = compiled_in(passed, lambda: generate([[1, 2, 3]], 3, key=0))
    assert names and passes >= len(names), (passes, names)
    rollout = RolloutScheduler.sampled(objective, lambda text, record: float(len(text) % 3), groups=2,
                                       max_new_tokens=4, sampling=sampling)
    state = Trainer(objective, optax.sgd(.01), key=jax.random.key(1)).initial_state()
    prompts = {"prompt": np.array([[0, 0, 1, 2], [3, 4, 5, 6]], np.int32),
               "prompt_length": np.array([2, 4], np.int32),
               "data_source": np.array([[97], [98]], np.int32),
               "ground_truth": np.array([[49], [50]], np.int32),
               "extra_info": np.zeros((2, 1), np.int32)}
    names, passes = compiled_in(passed,
                                lambda: rollout(state, prompts, jax.random.key(3), objective=objective))
    assert names and passes >= len(names), (passes, names)


def test_a_program_returning_a_token_compiles_at_the_compile_point():
    """A program that returns a token beside an array (`jax.lax.create_token`) compiles through Dew's compile
    point and runs: its outputs' weak types read for its arrays alone, the token having none, where reading
    every output's crashed its compile (row 11786's review, F2)."""
    from dew.nn.kernels.options import owned_program

    program = owned_program(lambda x: (x + 1, jax.lax.create_token()))
    x = np.arange(4, dtype=np.float32)
    value, token = program(x)
    token.block_until_ready()
    np.testing.assert_array_equal(np.asarray(value), x + 1)
    with options.compiled_together():
        shape, abstract = program(x)
    with options.collecting():
        prepared, collected = program(x)
    assert shape.shape == prepared.shape == value.shape
    assert abstract == collected == jax.typeof(token)


@pytest.mark.parametrize("major_to_minor", [(0, 1), (1, 0)], ids=["row-major", "column-major"])
def test_a_pass_over_shapes_returns_each_result_in_the_layout_its_program_states(major_to_minor):
    """A program's results as a pass over shapes returns them (`options._outputs`: its `out_info` with each
    trace's weak type) keep the device-local layout the program states for them beside their sharding, so a
    consumer prepared over them is keyed as a call over its arrays is (`options.abstract_signature`): a
    result of a layout not its device's default returned as a default-layout shape keyed a consumer prepared
    over it for another array. Both orders on the current device, at most one of them its default."""
    from jax.experimental.layout import Format, Layout

    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    stated = jax.ShapeDtypeStruct((8, 128), np.float32, sharding=Format(Layout(major_to_minor), sharding))
    returned = options._outputs((stated,), (True,))
    assert options.abstract_signature(returned) == options.abstract_signature(
        (stated.update(weak_type=True),)), returned
