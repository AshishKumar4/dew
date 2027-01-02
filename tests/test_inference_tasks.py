"""Generation tasks bind a model, its weights and its host processing."""

import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, decoder, initialized, live_buffers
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


def test_a_task_rebound_to_another_loop_cuts_its_stacked_tree_as_that_decoder_reads_it():
    """A task over a tree laid out as a decode of a loop over all four layers lays it out by default
    (`TextGeneration.placed`), rebound under a run naming the unrolled scan (`layer_scan="plain"`) to a
    decoder looping layers 1 and 2 twice: the two decoders cut the tree into runs of their own
    (`decoder_stages.runs`, as a decode lays a store out whatever the run names of how a call runs its stack),
    and the rebound task generates the tokens its decoder generates over the tree a layer at a time (row
    21944: both stated no runs under the plain scan, and the rebound one read the stack of four layers as its
    own)."""
    import dataclasses

    from dew.nn.backbones.decoder_stages import runs
    from dew.nn.kernels import generation

    model = decoder().clone(num_layers=4)
    # Held on the host, as a load holds them: a decode lays out its own copy (a device tree is lent as is).
    variables = jax.device_get(initialized(model))
    greedy = Sampling(temperature=0.0)
    whole, inner = model.with_passes(2, (0, 4)), model.with_passes(2, (1, 3))
    assert whole is not None and inner is not None
    laid = jax.device_get(TextGeneration(whole, variables, sampling=greedy).placed)
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    with generation.chosen(layer_scan="plain"):
        assert runs(whole, variables) != runs(inner, variables)
        rebound = dataclasses.replace(TextGeneration(whole, laid, sampling=greedy), model=inner)
        reference = TextGeneration(inner, variables, sampling=greedy)
        drawn, expected = (task(prompt, max_new_tokens=3, key=0).host().tokens
                           for task in (rebound, reference))
    np.testing.assert_array_equal(drawn, expected)
