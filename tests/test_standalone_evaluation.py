"""Standalone evaluation uses the same variables, RNG and metrics as fit."""



from dew.nn.backbones.causal_transformer import CausalTransformer


def tiny_decoder(**fields):
    """An eight-token decoder small enough to evaluate in a test, with `fields` changed."""
    return CausalTransformer(**{"vocab_size": 8, "emb_features": 16, "num_layers": 1, "num_heads": 2,
                                "mlp_features": 32, "max_seq_len": 16, "dtype": "float32",
                                **fields})
