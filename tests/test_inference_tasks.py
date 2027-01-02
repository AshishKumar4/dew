"""Generation tasks bind a model, its weights and its host processing."""

import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, decoder, live_buffers
from serving_support import assert_same_draws

from dew.inference import TextGeneration
from dew.interop import Pretrained
from dew.interop.weights import decoding_storage
from dew.sampling import Sampling, generate

FIXTURES = Path(__file__).parent / "fixtures" / "hf"
SAMPLING = Sampling(temperature=0.8, top_k=5, eos_token_ids=(3, 9))


@attending("xla")
@pytest.mark.parametrize("family", ["llama-tiny", "diffusion-gemma-workflow"])
def test_decoding_fp32_masters_draws_what_a_bf16_storage_load_draws(family):
    """A bf16 model over fp32 masters decodes at bf16 storage: the weights it
    casts once are those a load at bf16 storage reads, and its generation
    draws what that load's draws, autoregressive or block by block; so does a
    task bound to the masters split for training (each policy snapshot an RL
    step binds), which reads them where they lie, holding no device buffer
    beside them (row 14411: it held a bf16 copy of every leaf)."""
    from test_interop import assert_parameter_storage

    from dew.batch import freeze

    def buffers() -> set:
        gc.collect()
        return set(live_buffers())

    masters, native = (Pretrained.load(FIXTURES / family, dtype="bfloat16",
                                       max_seq_len=32, **storage)
                       for storage in ({}, {"param_dtype": "bfloat16"}))
    stored = decoding_storage(masters.model, masters.variables)
    assert_parameter_storage(masters.variables, stored, lambda path: path[0] == "params")
    for cast, loaded in zip(jax.tree.leaves(stored), jax.tree.leaves(native.variables), strict=True):
        assert cast.dtype == loaded.dtype
        np.testing.assert_array_equal(cast, loaded)
    if family == "llama-tiny":
        prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
        split = freeze(masters.variables, lambda path: "mlp" in path)
        before = buffers()
        placed = TextGeneration(masters.model, split, None).placed
        assert buffers() <= before
        wide, borrowed, narrow = (
            generate(model, variables, prompts, 5, key=3, sampling=SAMPLING) for model, variables in
            ((masters.model, masters.variables), (masters.model, placed), (native.model, native.variables)))
        fields = ("tokens", "lengths", "terminated", "behavior_log_probs", "raw_log_probs")
    else:
        prompts = ["<bos> t5 t7 t9 t11", "<bos> t6 t8 t10 t12"]
        wide, narrow = (source.block_generation()(prompts, 7, key=11) for source in (masters, native))
        borrowed = wide
        fields = ("tokens", "lengths", "terminated", "decoder_steps")
    for field in fields:
        np.testing.assert_array_equal(getattr(wide, field), getattr(narrow, field))
        np.testing.assert_array_equal(getattr(borrowed, field), getattr(narrow, field))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis", ["stage", "sequence"])
def test_a_task_on_a_stage_or_sequence_mesh_generates_its_stack_and_sequences_whole(axis):
    """A task whose weights lie on a mesh with a stage or a sequence axis generates what the task off the
    mesh does, its prefill and each cached step on the mesh with its stack and sequences run whole
    (`sharding.whole`), as a server decodes: one token a step leaves nothing to pipeline, a cached forward
    refuses a pipeline, which the mesh in context would otherwise run, and an attention exchanging no
    sequence places none of its operands over the sequence axis, where the logical rules still split its
    queries, keys and values over positions each device then attended apart (row 17061): its prompts and
    cache of lengths the axis divides, its attention the template's, which maps over the mesh's shards."""
    from dew.inference.loading import place
    from dew.nn.kernels.generation import chosen
    from dew.training import Layout, MeshSpec

    model = decoder().clone(num_layers=2)
    variables = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    task = TextGeneration(model, variables, sampling=SAMPLING)
    placed = task.bind(place(task.variables, MeshSpec(**{axis: 2}), Layout()))
    rows = [[1, 2, 3, 4], [5, 6, 7, 8]]
    with chosen(attention="rime"):
        assert_same_draws(placed(rows, 4, key=jax.random.key(1)), task(rows, 4, key=jax.random.key(1)))
