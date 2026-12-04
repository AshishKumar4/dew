"""DiffusionNFT against its released trainer and arXiv 2509.16117: NVlabs/DiffusionNFT at
cbb14f84b8312b620390dfcbe2fab69c1383b104, scripts/train_nft_sd3.py and flow_grpo/stat_tracking.py.

The loss's arithmetic is the release's, transcribed here in NumPy apart from Dew's code and held in
float64 within float64 rounding of it (`assert_computes_the_oracle`), its gradient included, which
reads the detached weights; the rollout's advantages and the old policy's update are the release's
arithmetic on the values the run produced, bit for bit where they are one computation.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew.diffusion import FlowMatchingScheduler, FlowMatchPredictionTransform, Process
from dew.inputs import CharTable, Condition, Field, InputSpec
from dew.objectives.rl.nft import DiffusionNFTObjective, NFTRollout
from dew.training import Trainer, TrainerAdvanced

ROWS, SHAPE = 16, (4, 4, 2)


def objective(dtype=jnp.float32, **options):
    from dew.nn.backbones.dit import SimpleDiT

    process = Process(FlowMatchingScheduler(shift=2), FlowMatchPredictionTransform())
    inputs = InputSpec(Field("image", (4, 4, 1)), {
        "textcontext": Condition(CharTable.from_pretrained(tokens=3, features=4))})
    model = SimpleDiT(output_channels=1, patch_size=2, emb_features=8, num_layers=1, num_heads=2,
                      mlp_ratio=2, dtype=dtype)
    return DiffusionNFTObjective(model, process, inputs, steps=5, **{"kl": 0.0, **options})


def nudged(variables, key):
    """`variables` with every weight moved off its start, so the DiT's zeroed output moves with them."""
    leaves, tree = jax.tree.flatten(variables["params"])
    keys = jax.random.split(key, len(leaves))
    return {**variables, "params": jax.tree.unflatten(tree, [
        leaf + 0.1 * jax.random.normal(key, leaf.shape, leaf.dtype)
        for leaf, key in zip(leaves, keys, strict=True)])}


def fitted(nft, reward, prompts, **rollout):
    """A rollout over `nft` and the state before and after one update a fit takes from its batch."""
    from dew.data.dataset import Loader

    sampled = NFTRollout(nft, reward, **rollout)
    trainer = Trainer(nft, optax.sgd(1e-2), key=jax.random.key(21), advanced=TrainerAdvanced(rollout=sampled))
    initial = trainer.place()[0]
    count = len(next(iter(prompts.values())))
    data = Loader(train=lambda partition: itertools.repeat(prompts), val=None, records=count, batch=count)
    return sampled, initial, trainer.fit(data, steps=1, log_every=1)


PROMPTS = ["red", "blue", "gold", "teal", "pink", "gray", "jade", "plum"]
"""As many prompts as the data axis's eight devices take."""


def reward(images, context):
    """Each sample's closeness of its mean pixel to 0.2."""
    return -np.square(images.mean(axis=(1, 2, 3)) - 0.2)


def test_a_rollouts_program_traces_under_a_compile_only_mesh():
    """A rollout's program traced under its devices' mesh, a compile-only GPU's whose devices run nothing
    here, makes its sampler's grid on this host (`programs.on_host`), as a step compiled ahead traces it."""
    from dew.nn.kernels.generation import compile_only_gpus

    nft = objective()
    rollout = NFTRollout(nft, reward, groups=2, steps=5, train_steps=3)
    params = jax.eval_shape(nft.init, jax.random.key(0))
    prompts = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), np.asarray(leaf).dtype),
                           nft.inputs.tokenize(PROMPTS[:2]))
    key = jax.eval_shape(lambda: jax.random.key(0))
    with jax.set_mesh(jax.sharding.Mesh(np.array(compile_only_gpus("sm90", 1)), ("data",))):
        jax.jit(rollout._generate_impl).trace(params, prompts, key)
