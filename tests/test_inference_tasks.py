"""Generation tasks bind a model, its weights and its host processing."""

import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import attending, decoder
from serving_support import assert_same_draws

from dew.data.dataset import Loader
from dew.inference import BlockGeneration, TextGeneration
from dew.interop import Pretrained
from dew.interop.weights import decoding_storage
from dew.objectives.lm import LMObjective
from dew.sampling import Sampling, generate


class Counting(nn.Module):
    """A user's own block denoiser, no Dew class: its prefix cache counts the
    clean tokens it encoded, and it scores each canvas slot as its own
    position, the one it is handed or else the next past them, modulo the
    vocabulary, so a canvas commits the next positions in order."""

    vocab_size: int = 11
    canvas_length: int = 4
    max_seq_len: int = 16

    def init_cache(self, batch_size):
        self.put_variable("cache", "length", jnp.zeros((batch_size,), jnp.int32))

    def encode(self, tokens, **fields):
        self.put_variable("cache", "length", self.get_variable("cache", "length") + tokens.shape[1])
        return jnp.zeros((*tokens.shape, self.vocab_size))

    @nn.compact
    def __call__(self, tokens, *, self_conditioning_logits=None, self_conditioning_mask=None, positions=None):
        scale = self.param("scale", nn.initializers.constant(30.0), ())
        encoded = (self.get_variable("cache", "length") if self.has_variable("cache", "length")
                   else jnp.zeros(tokens.shape[0], jnp.int32))
        position = encoded[:, None] + jnp.arange(tokens.shape[1]) if positions is None else positions
        return scale * jax.nn.one_hot(position % self.vocab_size, self.vocab_size)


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
        return {(shard.device, shard.data.unsafe_buffer_pointer())
                for array in jax.live_arrays() for shard in array.addressable_shards}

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


@attending("xla")
def test_a_pretrained_bundle_fine_tunes_identically_to_explicit_wiring():
    from dew import Trainer
    from dew.objectives.base import Step

    source = Pretrained.load(FIXTURES / "llama-tiny", dtype="float32",
                             max_seq_len=8)
    options = {"ema_decay": None, "head_chunks": 1, "pad_id": 0, "z_loss": 1e-4}
    explicit = LMObjective(source.model, 4, variables=source.variables, **options)
    bundled = LMObjective(source, 4, **options)
    key = jax.random.key(41)
    np.testing.assert_array_equal(jax.tree.leaves(bundled.init(key))[0],
                                  jax.tree.leaves(source.variables)[0])
    count = max(2, jax.device_count())
    batch = {"text": np.tile(np.asarray([[1, 3, 5, 7, 0], [2, 4, 6, 8, 9]], np.int32),
                              (count // 2, 1))}
    step = Step(step=jnp.asarray(0), key=jax.random.key(13), ema=None)
    def loss(objective):
        return jax.jit(objective.scalar_loss)(objective.init(key), batch, step)[0]
    np.testing.assert_array_equal(loss(bundled), loss(explicit))
    data = Loader(train=lambda partition: iter([batch]), val=None, records=count, batch=count)
    states = [Trainer(objective, optax.adamw(1e-3), key=key).fit(
        data, steps=1, log_every=100, checkpoint_every=None) for objective in (explicit, bundled)]
    assert int(states[1].updates) == 1
    for actual, expected in zip(
        jax.tree.leaves(states[1].variables), jax.tree.leaves(states[0].variables), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert any(not np.array_equal(actual, initial) for actual, initial in
               zip(jax.tree.leaves(states[1].variables), jax.tree.leaves(source.variables), strict=True))


@attending("xla")
def test_a_diffusion_gemma_source_generates_canvases_without_likelihood_claims():
    loaded = Pretrained.load(FIXTURES / "diffusion-gemma-workflow", dtype="float32",
                             max_seq_len=32)
    task = loaded.block_generation()
    assert isinstance(task, BlockGeneration)
    prompts = ["<bos> t5 t7 t9 t11", "<bos> t6 t8 t10 t12"]
    result = task(prompts, 7, key=jax.random.key(11))
    with np.load(FIXTURES / "diffusion-gemma-workflow" / "reference.npz") as reference:
        np.testing.assert_array_equal(result.tokens, reference["tokens"][:, :12])

    rebound = task.bind(jax.tree.map(lambda leaf: leaf * 0.5, loaded.variables))
    assert not np.array_equal(rebound(prompts, 7, key=jax.random.key(11)).tokens, result.tokens)


@pytest.mark.mesh(devices=1)
def test_a_task_moves_onto_a_mesh_with_the_variables_it_holds():
    """A task holds its variables frozen. Placed on a mesh and bound back,
    they draw what the task drew before: `stream`, which updates a tree's
    dict nodes in place, took the frozen tree's nodes for leaves and refused
    them."""
    from dew.inference.loading import place
    from dew.training import Layout, MeshSpec

    model = decoder()
    task = TextGeneration(
        model, model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)), sampling=SAMPLING
    )
    placed = task.bind(place(task.variables, MeshSpec(), Layout(min_shard=1)))
    assert {len(leaf.sharding.device_set) for leaf in jax.tree.leaves(placed.variables)} == {
        jax.device_count()
    }
    rows = [[1, 2, 3], [4, 5, 6]]
    # The draws to the bit; the likelihoods are two programs' of one arithmetic (each mesh's), which check
    # 1 holds over meshes (test_serving's mesh rows), not here.
    assert_same_draws(placed(rows, 5, key=jax.random.key(1)), task(rows, 5, key=jax.random.key(1)))


@pytest.mark.mesh(devices=2)
def test_a_task_on_a_mesh_traces_its_generation_on_that_mesh():
    """A task whose weights lie on a mesh traces its generation on that mesh, as a server's steps and a
    scorer's passes do: a layer that maps its kernel over the mesh's shards (attention's
    `on_attention_shards`) found no mesh in a generation's trace and mapped nothing, the partitioner then
    placing the kernel's query apart from its cache (cuDNN's attention refused them)."""
    from jax.core import Tracer

    from dew.inference.loading import place
    from dew.training import Layout, MeshSpec

    model = decoder()
    variables = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    task = TextGeneration(model, place(variables, MeshSpec(), Layout(min_shard=1)), sampling=SAMPLING)
    seen = []

    def observed(next_fun, args, kwargs, context):
        # The decoder's own calls a generation's prefill and each decode step trace, of traced values; a
        # question of its configuration asked before them (its layers' kinds, a refusal) traces nothing.
        traced = any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves((args, kwargs)))
        if isinstance(context.module, type(model)) and traced:
            seen.append(jax.sharding.get_abstract_mesh())
        return next_fun(*args, **kwargs)

    with nn.intercept_methods(observed):
        task([[1, 2, 3], [4, 5, 6]], 3, key=jax.random.key(1))
    held = task.mesh
    assert held is not None and seen, seen
    assert all(mesh.axis_names == held.axis_names and mesh.shape == held.shape for mesh in seen), seen


@pytest.mark.mesh(devices=2)
def test_a_task_on_a_stage_mesh_generates_its_stack_whole():
    """A task whose weights lie on a mesh with a stage axis generates what the task off the mesh does, its
    stack run whole (`sharding.whole`), as a server decodes: one token a step leaves nothing to pipeline,
    and a cached forward refuses a pipeline, which the mesh in context would otherwise run."""
    from dew.inference.loading import place
    from dew.training import Layout, MeshSpec

    model = decoder().clone(num_layers=2)
    variables = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    task = TextGeneration(model, variables, sampling=SAMPLING)
    staged = task.bind(place(task.variables, MeshSpec(stage=2), Layout()))
    rows = [[1, 2, 3], [4, 5, 6]]
    assert_same_draws(staged(rows, 3, key=jax.random.key(1)), task(rows, 3, key=jax.random.key(1)))


@attending("xla")
@pytest.mark.mesh
def test_a_placed_diffusion_gemma_task_keeps_its_rows_sharded_and_draws_the_same_canvases():
    """Placed under the trainer's layout, a canvas task shards its weights,
    splits rows over the mesh's batch axes and reads them back from `host()`;
    with one row per device there is no padding, so the batch-wide canvas
    draw matches the single-device one row for row."""
    from dew.inference.loading import place
    from dew.nn.inputs import request_axes
    from dew.training import Layout, MeshSpec

    loaded = Pretrained.load(FIXTURES / "diffusion-gemma-workflow", dtype="float32",
                             max_seq_len=32)
    plain = loaded.block_generation()
    placed = plain.bind(place(loaded.variables, MeshSpec(fsdp=2), Layout(min_shard=2 ** 6)))
    assert any("fsdp" in str(leaf.sharding.spec) for leaf in jax.tree.leaves(placed.variables))
    prompts = ["<bos> t5 t7 t9 t11", "<bos> t6 t8 t10 t12"] * (jax.device_count() // 2)
    result = placed(prompts, 7, key=11)
    placed_on = result.tokens.sharding
    assert placed_on.spec == jax.sharding.PartitionSpec(request_axes(placed_on.mesh))
    assert result.rows == len(prompts) and result.prompt_width == 5
    rows = result.host()
    np.testing.assert_array_equal(rows.tokens, plain(prompts, 7, key=11).host().tokens)
    assert result.text == plain.decode(plain(prompts, 7, key=11))
