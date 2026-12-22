"""A model whose head a run holds frozen, in its frozen split of its variables (`dew.batch.freeze`): a tied
embedding or an untied head frozen is read as its head all the same, one matrix where the head is one, at the
one boundary every head read passes (`dew.nn.protocols.head_table`, row 19372)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from reference_error import assert_rows_near

from dew.batch import FROZEN, TEXT_KEY, freeze, leaves_by_path
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.protocols import head_table
from dew.objectives import DistillationObjective
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.objectives.lm.chunked import head_cross_entropy, model_logits
from dew.training import Checkpoints, Trainer

TIED = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                         max_seq_len=16, dtype=jnp.float32)
HEADS = {
    # The embedding frozen, the head tied to it.
    "tied": (TIED, "embed"),
    # An untied head frozen, the embedding trained.
    "untied": (TIED.clone(tie_embeddings=False), "lm_head"),
}
"""Each model and the name its frozen leaves' paths hold."""
# A row a device, as a run's batch splits.
BATCH = {TEXT_KEY: jax.random.randint(jax.random.key(5), (jax.device_count(), 9), 1, 64, jnp.int32)}
TILE = (4, 16)


def drawn(model: CausalTransformer):
    """`model`'s variables drawn over the test's batch."""
    return nn.unbox(model.init(jax.random.key(0), BATCH[TEXT_KEY]))


def split(model: CausalTransformer, frozen: str):
    """`model`'s draw with every leaf whose path names `frozen` held frozen (`freeze`)."""
    held = freeze(drawn(model), lambda path: not any(frozen in str(part) for part in path))
    assert leaves_by_path(held[FROZEN]), held.keys()
    return held


@pytest.mark.parametrize("head", sorted(HEADS))
def test_a_head_frozen_in_a_runs_split_is_read_as_its_head(head):
    """A model's head read over a run's frozen split of its variables, its head's leaves frozen: one matrix
    (`head_table`), its logits (`model_logits`) and its tiled cross entropy (`head_cross_entropy`) each as
    the same read over the variables unsplit."""
    model, frozen = HEADS[head]
    held, whole = split(model, frozen), drawn(model)
    states = jax.random.normal(jax.random.key(1), (2, 8, 32), jnp.float32)
    targets = jax.random.randint(jax.random.key(2), (2, 8), 0, 64)
    table, unsplit = head_table(model, held), head_table(model, whole)
    assert table is not None and unsplit is not None
    np.testing.assert_array_equal(table.logits(states), unsplit.logits(states))
    np.testing.assert_array_equal(model_logits(model, held, states), model_logits(model, whole, states))
    jax.tree.map(np.testing.assert_array_equal,
                 head_cross_entropy(model, held, states, targets, 4, tile=TILE),
                 head_cross_entropy(model, whole, states, targets, 4, tile=TILE))


def distilled(model: CausalTransformer, variables) -> DistillationObjective:
    """A tiled distillation whose student holds `variables`, its teacher `model`'s draw."""
    objective = DistillationObjective(LMObjective(model, 8, ema_decay=None, variables=variables),
                                      LMObjective(model, 8, ema_decay=None, variables=drawn(model)),
                                      alpha=0.25)
    assert objective.tile_head(TILE) is not None
    return objective


@pytest.mark.parametrize("head", sorted(HEADS))
def test_a_distillation_whose_students_head_is_frozen_reads_it_tiled_learns_and_resumes(head, tmp_path):
    """A tiled distillation whose student holds its head frozen: the student's head is read as one matrix,
    tiled (`head_program`), its loss and each trained leaf's gradient those of the student trained whole;
    and a run of it resumed from its first step's checkpoint steps as the run straight through, its frozen
    leaves the draw's."""
    model, frozen = HEADS[head]
    held, whole = distilled(model, split(model, frozen)), distilled(model, drawn(model))
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(1), ema=None)

    def learned(objective):
        variables = nn.unbox(objective.init(jax.random.key(0)))

        def loss(trainable):
            return objective.scalar_loss({**variables, "params": trainable}, BATCH, step)[0]
        return jax.jit(jax.value_and_grad(loss))(variables["params"])

    (frozen_loss, frozen_grads), (whole_loss, whole_grads) = learned(held), learned(whole)
    variables = nn.unbox(held.init(jax.random.key(0)))
    assert held.student.output_table(held.student_variables(variables)) is not None
    assert_rows_near([[frozen_loss]], [[whole_loss]], "frozen head loss", scaled=1e-6)
    grads = leaves_by_path(whole_grads)
    for path, grad in leaves_by_path(frozen_grads).items():
        assert_rows_near(np.reshape(grad, (1, -1)), np.reshape(grads[path], (1, -1)), str(path), scaled=1e-6)

    def trainer(folder: str) -> Trainer:
        return Trainer(held, optax.sgd(0.1), key=jax.random.key(0),
                       checkpoints=Checkpoints(str(tmp_path / folder)))

    straight = trainer("straight").fit(BATCH, steps=2, log_every=100)
    trainer("resumed").fit(BATCH, steps=1, checkpoint_every=1, log_every=100)
    resumed = trainer("resumed").fit(BATCH, steps=2, resume="require", log_every=100)
    assert int(resumed.step) == int(straight.step) == 2
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(resumed.variables["params"]),
                                 jax.tree.leaves(straight.variables["params"]), strict=True):
        assert_rows_near(np.reshape(got, (1, -1)), np.reshape(want, (1, -1)), jax.tree_util.keystr(path),
                         scaled=1e-6)
    kept = leaves_by_path(split(model, frozen)[FROZEN])
    held_frozen = {path: leaf for path, leaf in leaves_by_path(resumed.variables[FROZEN]).items()
                   if path in kept}
    assert held_frozen, sorted(kept)
    for path, leaf in held_frozen.items():
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(kept[path]))
