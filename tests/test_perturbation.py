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
from scipy import stats

from dew.batch import FROZEN
from dew.data import Memory
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.multimodal import MultimodalTransformer
from dew.nn.vision import GemmaProjector, SiglipVision
from dew.objectives.base import Step
from dew.objectives.lm import IndexerTraining, LMObjective
from dew.objectives.perturbation import NodePerturbation
from dew.objectives.supervised import Supervised
from dew.training import Layout, Trainer, TrainerAdvanced

LAYOUT = Layout(min_shard=1, tolerance=1.0)
ESTIMATES = 256
"""Independent steps' estimates a test of the estimator's expectation averages."""


def squared(outputs, batch):
    """Each example's squared error against its target, averaged over any axes between."""
    return jnp.sum(jnp.square(outputs.astype(jnp.float32) - batch["y"]), -1)


class Forward(NodePerturbation, Supervised):
    """`Supervised` trained by node perturbation."""


@jax.custom_vjp
def forward_only(x):
    return x


def _refused(x):
    return x, None


def _backward(_, cotangent):
    raise RuntimeError("the model was differentiated")


forward_only.defvjp(_refused, _backward)


class Linear(nn.Module):
    """Two Dense layers with no nonlinearity between them, and a scale no Dense holds, computed in
    `dtype`; with `refuse_backward`, a model whose derivative raises."""

    refuse_backward: bool = False
    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, x):
        hidden = nn.Dense(4, dtype=self.dtype)(x)
        out = nn.Dense(2, dtype=self.dtype)(hidden) * self.param("scale", nn.initializers.ones, ())
        return forward_only(out) if self.refuse_backward else out


class General(nn.Module):
    """Two DenseGeneral layers: the first contracts the input axes `axis` names, which need be neither
    trailing nor in order, the second the rest, and a scale no layer holds."""

    axis: tuple[int, ...] | range

    @nn.compact
    def __call__(self, x):
        first = nn.DenseGeneral(4, axis=self.axis)(x)
        rest = tuple(range(-first.ndim + 1, 0))
        return nn.DenseGeneral(2, axis=rest)(first) * self.param("scale", nn.initializers.ones, ())


SITES = {
    "dense": (Linear, (3,), ("Dense_0", "Dense_1")),
    "bfloat16-sites": (lambda: Linear(dtype=jnp.bfloat16), (3,), ("Dense_0", "Dense_1")),
    "trailing-general": (lambda: General(axis=(-2, -1)), (3, 5), ("DenseGeneral_0", "DenseGeneral_1")),
    "inner-axis-general": (lambda: General(axis=(1,)), (3, 5, 2), ("DenseGeneral_0", "DenseGeneral_1")),
    "reordered-general": (lambda: General(axis=(3, 1)), (3, 5, 2), ("DenseGeneral_0", "DenseGeneral_1")),
    # An axis Flax takes as any sequence of ints (`_canonicalize_tuple`), a range among them.
    "range-general": (lambda: General(axis=range(1, 3)), (3, 5, 2), ("DenseGeneral_0", "DenseGeneral_1")),
}
"""Each model the expectation test estimates, its per-example input shape and its dense layers."""


def rows(sample: tuple[int, ...], seed: int = 0, count: int = 16) -> dict[str, np.ndarray]:
    """`count` examples of `sample`'s shape and a target of two features each."""
    generator = np.random.default_rng([0x50, seed])
    x = generator.normal(size=(count, *sample)).astype(np.float32)
    return {"x": x, "y": generator.normal(size=(count, 2)).astype(np.float32)}


def gradient(objective, variables, batch, key) -> dict:
    """The derivative of the objective's reduced loss in its trained parameters, as the trainer asks for
    it of one microbatch (`parameter_loss`): the estimate, for a perturbing objective."""
    return jax.grad(parameter_loss(objective, variables, batch, Step(jnp.asarray(0), key, None)))(
        variables["params"])


def estimated(objective, variables, batch) -> dict:
    """`ESTIMATES` independent steps' estimates, stacked on a leading axis."""
    keys = jax.random.split(jax.random.key(1), ESTIMATES)
    return jax.vmap(jax.jit(lambda key: gradient(objective, variables, batch, key)))(keys)


def rejected(drawn, exact) -> float:
    """The least p-value of Student's one-sample t-test of the draws against `exact`, coordinate by
    coordinate: a correct estimator's falls below one in a billion in no coordinate. A coordinate every
    draw leaves at one value, an embedding's row no id reads, is that value exactly, or rejected outright."""
    drawn, exact = np.asarray(drawn, np.float64), np.asarray(exact, np.float64)
    constant = np.all(drawn == drawn[0], axis=0)
    if not np.array_equal(drawn[0][constant], exact[constant]):
        return 0.0
    varying = ~constant
    return float(stats.ttest_1samp(drawn[:, varying], exact[varying]).pvalue.min()) if varying.any() else 1.0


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


class Normed(nn.Module):
    """A Dense layer, a batch norm and a classifier of three classes, its norm training under `train`."""

    @nn.compact
    def __call__(self, x, train: bool = False):
        hidden = nn.BatchNorm(use_running_average=not train)(nn.Dense(4)(x))
        return nn.Dense(3)(hidden)


def labelled() -> Memory:
    generator = np.random.default_rng(9)
    x = generator.normal(size=(16, 3)).astype(np.float32)
    return Memory([{"x": row, "label": np.int32(index % 3)} for index, row in enumerate(x)])


class Mapped(nn.Module):
    """A Dense mapped over its rows, its calls inside the map."""

    @nn.compact
    def __call__(self, x):
        return nn.vmap(nn.Dense, variable_axes={"params": None}, split_rngs={"params": False})(2)(x)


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
