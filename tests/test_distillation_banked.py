"""Distillation over banked layer stacks: a run whose CPU owns its variables (`Layout(host=...)`) over scanned
stacks, each run of layers a bank, sharing its student's frozen rows with its teacher (`shared_frozen`)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from test_distillation import _hosted_fit

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives import DistillationObjective
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer


def test_a_scanned_hosted_distillation_shares_its_students_frozen_rows_and_leaves_its_objectives_as_held():
    """A run whose CPU owns its variables over scanned stacks (`Layout(host=...)`, each run of layers a
    bank) of a student sharing with its teacher the frozen leaves of one layer of a run (row 19304: the
    teacher's bank lost the run, the loss looked for the layer's own entry), and of every layer of it (the
    student's frozen bank whole), steps as the run sharing nothing does; the objectives it read hold their
    layers' shapes and seed another run (row 19303: each bank was left at every layer's path)."""
    from dew.batch import FROZEN, freeze, leaves_by_path

    model = CausalTransformer(vocab_size=32, num_layers=2, emb_features=16, num_heads=2, num_kv_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16, dtype="bfloat16")

    def drawn():
        return nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 8), jnp.int32)))

    shapes = jax.tree.map(np.shape, drawn())
    batch = {"text": jax.random.randint(jax.random.key(5), (2, 9), 0, 32)}
    for trainable in (lambda path: "layers_0" not in path, lambda path: "norm" not in path[-2]):
        student_vars = freeze(drawn(), trainable)
        shared = tuple(sorted(leaves_by_path(student_vars[FROZEN])))
        states = []
        for sharing in (shared, ()):
            student = LMObjective(model, 8, ema_decay=None, variables=freeze(drawn(), trainable))
            teacher = LMObjective(model, 8, ema_decay=None, variables=drawn())
            distilled = DistillationObjective(student, teacher, alpha=0.25, shared_frozen=sharing)
            states.append(_hosted_fit(distilled, batch))
            assert jax.tree.map(np.shape, teacher.held_variables()) == shapes
        for got, want in zip(jax.tree.leaves(states[0].variables["params"]),
                             jax.tree.leaves(states[1].variables["params"]), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    # The objectives a placed run read seed another run, its stacks unscanned.
    again = Trainer(DistillationObjective(student, teacher, alpha=0.25), optax.sgd(0.01),
                    key=jax.random.key(7), mesh=MeshSpec().build(jax.devices()[:1]))
    assert int(again.fit(batch, steps=1, log_every=100).step) == 1
