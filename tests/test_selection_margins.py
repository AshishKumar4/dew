"""The selection margins check-1 sites filter their draws by (`selection_margins`)."""

from pathlib import Path

import numpy as np
import pytest
from model_support import attending

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


def captured(near: float) -> dict:
    """One indexer call over one query and four keys: the first scored 5, the other three scored zero,
    each of the three disagreed with by both heads, the third's best agreement at `-near`."""
    scores = np.asarray([[[5.0, 0.0, 0.0, 0.0]]])
    agreements = np.asarray([[[[3.0, -1.0, -0.5, -3.0], [1.0, -2.0, -near, -1.0]]]])
    return {"intermediates": {"indexer": {"scores": (scores,), "agreements": (agreements,)}}}


@pytest.mark.parametrize("mixture, routed", [
    ({"layers": None, "hash_layers": [0]}, True),
    ({"hash_layers": [0]}, True),
    ({"layers": [0, 1], "hash_layers": [0, 1]}, False),
    ({"layers": [1, 2], "hash_layers": [0]}, True),
])
def test_a_mixture_routes_where_any_layer_it_holds_is_not_hashed(mixture, routed):
    """A mixture routes by its router's scores wherever one of its layers is not hashed: one naming no
    layers holds every decoder layer, as `CausalTransformer.sparse_layers` reads it (ledger 2739)."""
    import selection_margins

    assert selection_margins.routes({"num_layers": 3, "mixture": mixture}) == routed


@attending("reference")
def test_a_deepseek_v4_decoder_shows_every_selection_it_makes():
    """DeepSeek V4's tiny release selects by its compressed sparse attention's indexer and routes its
    layers past the hashed ones by score: the capture holds a selection from each compressed sparse
    attention layer and a router from each routed one, and their margin is finite (ledger 2739)."""
    import jax
    import jax.numpy as jnp
    import selection_margins

    from dew.interop import Pretrained

    loaded = Pretrained.load(FIXTURES / "deepseek-v4-tiny", dtype="float32")
    config = loaded.model_config
    assert selection_margins.selects(config)
    ids = jnp.asarray(np.random.default_rng(0x2739).integers(0, loaded.model.vocab_size, (2, 12)),
                      jnp.int32)
    captured = selection_margins.capture(loaded.model)(loaded.variables, ids)

    def layers(collection):
        return {str(path[0].key) for path, _ in jax.tree_util.tree_flatten_with_path(captured[collection])[0]}

    sparse = {f"layers_{index}" for index, kind in enumerate(config["layer_types"])
              if kind == "compressed_sparse_attention"}
    mixture = config["mixture"]
    routed = {f"layers_{index}" for index in set(mixture["layers"]) - set(mixture["hash_layers"])}
    assert sparse and layers("selections") == sparse
    assert routed and layers("intermediates") == routed
    assert np.isfinite(selection_margins.margin(config, captured, "deepseek_v4"))
