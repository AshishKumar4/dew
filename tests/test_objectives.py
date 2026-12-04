"""The Objective seam: an objective built on a compile-only GPU computes nothing (row 12259's witness)."""

import jax


def lm_objective(variables=None, **options):
    """A tiny decoder's language-model objective."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1,
                              mlp_features=16, max_seq_len=8)
    return LMObjective(model, seq_len=4, variables=variables, **options)


def test_a_decision_objective_is_built_computing_nothing():
    """A decision objective over a decoder, built with a compile-only GPU the default device, on which
    nothing computes (a GPU tier's prepare): its head's width read of its backbone's states traced for
    shapes alone (`DecoderWrapper.head_size`), its tokens and key made within the trace, where made outside
    they raised on such a device (row 12259)."""
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, Specials
    from dew.decision.layout import SegmentLayout
    from dew.nn.kernels.generation import compile_only_gpus

    layout = SegmentLayout.state_first_row(max_len=32, head_max_len=24, option_tokens=6)
    with jax.default_device(compile_only_gpus("sm80")[0]):
        objective = DecisionObjective(lm_objective().model, tokenizer=ByteTokenizer(),
                                      specials=Specials(None, 10, 0, "\x00", 255), layout=layout)
    assert objective.model is not None
