"""A fresh run's state as `Trainer.initial_state` builds it outside a trace: one program, its held trees the
objective's own arrays, an override of it applied once (rows 8682, 8730)."""


import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer


def test_a_run_from_layers_held_as_one_array_trains_each_in_buffers_of_its_own():
    """A held tree whose trained layers are one array (a layer repeated down a stack) starts a run whose state
    takes each layer in buffers of its own, as its start's program is given both and takes no buffer twice:
    it steps as the run whose layers are held apart, and leaves the held array alone."""
    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=2, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=8)
    drawn = nn.unbox(model.init(jax.random.key(1), jnp.zeros((1, 8), jnp.int32)))["params"]
    repeated = {**drawn, "layers_1": drawn["layers_0"]}
    batch = {"text": jax.random.randint(jax.random.key(2), (2, 9), 0, 13)}

    def stepped(params):
        objective = LMObjective(model, seq_len=8, ema_decay=None, variables={"params": params})
        trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                          mesh=MeshSpec().build(jax.devices()[:1]))
        return trainer.fit(batch, steps=1, log_every=100).variables["params"]

    before = jax.tree.map(np.asarray, drawn["layers_0"])
    trained, apart = stepped(repeated), stepped(jax.tree.map(jnp.copy, repeated))
    jax.tree.map(np.testing.assert_array_equal, trained, apart)
    jax.tree.map(np.testing.assert_array_equal, drawn["layers_0"], before)
