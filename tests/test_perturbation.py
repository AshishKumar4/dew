"""Training without backpropagation by node perturbation (`dew.objectives.perturbation`).

The estimate is the loss's gradient in expectation where the loss is quadratic in each layer's output and
every unit's loss reads its own output alone: an antithetic pair's reward is then exactly the derivative
along its jitter. Over many independent steps' keys, the estimates are the gradient JAX computes in
expectation, whatever layout a dense call contracts, in bfloat16 sites as in float32, and for statistics
that are a tuple: Student's t-test rejects in no coordinate. A language model's estimate is its
configured objective's, a z-loss among its terms, a tied head's rows the batch only predicts included,
once under a wrapper that delegates its head; a routed decoder's statistics take theirs, and an indexer's
warm-up its whole KL. An update read in two microbatches estimates what its batch whole does, each
example's jitter its own. A run trains with no derivative of its model taken, a batch norm's statistics
kept as the clean loss keeps them, a rematerialized decoder estimated as its unrolled twin is, and a
model whose layers are mapped is refused. The estimator's settings are its constructor's, which a run's
record holds.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from model_support import parameter_loss

from dew.batch import FROZEN
from dew.data import Memory
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.multimodal import MultimodalTransformer
from dew.nn.vision import GemmaProjector, SiglipVision
from dew.objectives.base import Step
from dew.objectives.lm import IndexerTraining, LMObjective
from dew.objectives.perturbation import NodePerturbation
from dew.training import Layout, Trainer, TrainerAdvanced

LAYOUT = Layout(min_shard=1, tolerance=1.0)


def squared(outputs, batch):
    """Each example's squared error against its target, averaged over any axes between."""
    return jnp.sum(jnp.square(outputs.astype(jnp.float32) - batch["y"]), -1)


@jax.custom_vjp
def forward_only(x):
    return x


def _refused(x):
    return x, None


def _backward(_, cotangent):
    raise RuntimeError("the model was differentiated")


forward_only.defvjp(_refused, _backward)


def gradient(objective, variables, batch, key) -> dict:
    """The derivative of the objective's reduced loss in its trained parameters, as the trainer asks for
    it of one microbatch (`parameter_loss`): the estimate, for a perturbing objective."""
    return jax.grad(parameter_loss(objective, variables, batch, Step(jnp.asarray(0), key, None)))(
        variables["params"])


class ForwardLM(NodePerturbation, LMObjective):
    """A language model trained by node perturbation."""


def text(seed: int = 0) -> dict[str, jax.Array]:
    """Eight rows of seven ids, two of each row's last targets padding."""
    tokens = np.random.default_rng([0x10, seed]).integers(1, 13, (8, 7)).astype(np.int32)
    tokens[:, -2:] = 0
    return {"text": jnp.asarray(tokens)}


def tied(kind: str):
    """A one-layer tied decoder, that decoder with an embedding of its own width (`embedding_features`),
    whose states reach the table through `project_out` (`Projection`), or under a multimodal wrapper
    whose head read delegates to the decoder's (`MultimodalTransformer.output_table`), and the path of
    its embedding's parameters."""
    decoder = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                                mlp_features=32, max_seq_len=8, dtype="float32",
                                embedding_features=8 if kind == "projected" else None)
    if kind != "wrapped":
        return decoder, ("embed_tokens", "embedding")
    return (MultimodalTransformer(decoder, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1,
                                                        num_heads=2, image_size=8, patch_size=4),
                                  GemmaProjector(text_width=16, patches_per_side=2, tokens_per_side=1),
                                  family="gemma3", image_token_id=1),
            ("language_model", "embed_tokens", "embedding"))


def test_an_indexer_warmup_trains_its_indexer_alone_without_backpropagation():
    """An indexer's warm-up, whose KL is no token's prediction, is estimated from its whole statistics:
    the estimate is its indexer's own tree, finite, a run's second step moves every indexer weight, and
    its frozen weights after one step and two are a backpropagated warm-up's, bit for bit."""
    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, head_dim=16,
                              mlp_features=64, max_seq_len=16,
                              mixer={"class": "mla", "fields": {
                                  "q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8,
                                  "qk_rope_head_dim": 8, "v_head_dim": 8, "index_topk": None,
                                  "index_n_heads": 2, "index_head_dim": 16}})
    objective = ForwardLM(model, 16, indexer=IndexerTraining("warmup"), draws=2)
    start = nn.unbox(objective.init(jax.random.key(0)))
    tokens = np.random.default_rng(0).integers(0, 64, (8, 17)).astype(np.int32)
    estimate = jax.jit(lambda key: gradient(objective, start, {"text": jnp.asarray(tokens)}, key))(
        jax.random.key(1))
    assert jax.tree.structure(estimate) == jax.tree.structure(start["params"])
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(estimate))
    def trained(objective, steps):
        data = Memory([{"text": row} for row in tokens]).repeat().batch(8)
        return Trainer(objective, optax.adam(1e-2), key=0, advanced=TrainerAdvanced(layout=LAYOUT)).fit(data,
                                                                                                        steps=steps).variables

    once, twice = trained(objective, 1), trained(objective, 2)
    backpropagated = trained(LMObjective(model, 16, indexer=IndexerTraining("warmup")), 2)
    for moved, held in zip(jax.tree.leaves(twice["params"]), jax.tree.leaves(once["params"]), strict=True):
        assert not np.array_equal(np.asarray(moved), np.asarray(held))
    frozen = [jax.tree.leaves(variables[FROZEN]) for variables in (twice, once, backpropagated)]
    for kept, *others in zip(*frozen, strict=True):
        for other in others:
            np.testing.assert_array_equal(np.asarray(kept), np.asarray(other))


def test_a_node_perturbations_moved_forwards_read_their_moved_parameters_not_the_steps_copies():
    """A step hands its forward compute copies of its matrices beside its parameters (`COPIES`), each the
    cast of the clean parameters, which the weight-space draws' moved forwards do not read: the estimate of
    a parameter no site holds, which the moved forwards alone make (a norm's scale), is the same whatever
    the copies hold (row 16708's review: a moved forward read each matrix's clean copy on both signs, and a
    moved head its clean table's)."""
    from dew.training.narrow import forward_variables

    model = tied("plain")[0].clone(dtype=jnp.bfloat16)
    objective = ForwardLM(model, 6)
    variables = nn.meta.unbox(objective.init(jax.random.key(0)))

    def estimate(shift: float) -> dict:
        compute = {"params": jax.tree.map(lambda leaf: (leaf + shift).astype(jnp.bfloat16),
                                          variables["params"])}
        return gradient(objective, forward_variables(variables, compute), text(), jax.random.key(1))

    clean, poisoned = estimate(0.0), estimate(1.0)
    scales = [(jax.tree_util.keystr(path), leaf, other) for (path, leaf), other in
              zip(jax.tree_util.tree_leaves_with_path(clean), jax.tree.leaves(poisoned), strict=True)
              if path[-1].key == "scale"]
    assert scales
    moved = [name for name, leaf, other in scales if not np.array_equal(leaf, other)]
    assert not moved, moved
