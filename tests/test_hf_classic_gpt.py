"""Classic decoder ports against transformers 5.16.1, with nonzero biases."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, compiled_init

from dew.nn.backbones.causal_transformer import CausalTransformer


@attending("reference")
@pytest.mark.parametrize('bias', [False, True])
def test_exact_nanogpt_architecture_trains_through_dew(bias):
    """An ungated exact-GELU GPT block goes through the public trainer."""
    import optax

    from dew import Trainer
    from dew.data.dataset import Loader
    from dew.objectives.lm import LMObjective

    model = CausalTransformer(vocab_size=32, emb_features=16, num_layers=2, num_heads=2,
                              max_seq_len=8, position_embedding='learned', mlp='gelu_exact',
                              mlp_bias=bias, norm_type='layer', norm_bias=bias,
                              attention_bias=bias, qk_norm=False,
                              dropout_rate=.2, embedding_dropout_rate=.2, attention_dropout_rate=.2)
    rows = np.asarray([[2, 4, 8, 3, 2, 4, 8, 3, 2], [7, 3, 9, 5, 7, 3, 9, 5, 7]], np.int32)
    rows = np.tile(rows, (jax.device_count(), 1))
    variables = compiled_init(model, jax.random.key(0), jnp.asarray(rows[:, :-1]))
    objective = LMObjective(model, seq_len=8, ema_decay=None, variables=variables)
    data = Loader(train=lambda partition: iter({'text': rows} for _ in range(3)),
                   val=None, records=3 * len(rows), batch=len(rows))
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0))
    before = np.asarray(model.apply(variables, jnp.asarray(rows[:, :-1])))
    state = trainer.fit(data, steps=3)
    after = np.asarray(model.apply(state.variables, jnp.asarray(rows[:, :-1])))
    def loss(logits):
        return float(optax.softmax_cross_entropy_with_integer_labels(logits, jnp.asarray(rows[:, 1:])).mean())
    assert np.isfinite(loss(after)) and loss(after) < loss(before)


