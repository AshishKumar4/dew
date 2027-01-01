"""`DecisionObjective`: proper scoring rules, metrics, row encoding, and training through LoRA."""

import itertools
from dataclasses import replace

import numpy as np
from decision_support import TICKETS as EXAMPLES, decision_rows
from model_support import attending

from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import DecisionObjective, Specials
from dew.decision.layout import SegmentLayout
from dew.nn.backbones.causal_transformer import CausalTransformer

TOKENIZER = ByteTokenizer()
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
LAYOUT = SegmentLayout.state_first_row(max_len=96, head_max_len=48, option_tokens=8)


@attending("xla")
def test_a_training_read_of_rows_past_half_a_window_declares_one_document_a_window():
    """A decision run's training read in memory, its rows drawn by its layout's encoding after it holds them,
    declares from the fewest tokens that encoding lays each row out to (`LayoutRows.shortest`) the most
    documents a window holds: one, for rows longer than half a window, where it declared the objective's cap
    and the step read its windows packed (row 5916); its windows hold no more."""
    layout = replace(LAYOUT, max_len=192)
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=layout.max_len), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout)
    long = [replace(example, state=f"{example.state} " + "x" * 120) for example in EXAMPLES]
    opened = decision_rows(long, 4, objective=objective.data()).train(DataPartition())
    try:
        read = list(itertools.islice(opened, 2))
    finally:
        opened.close()
    assert objective.bounds.segments > 1 and {batch["tokens_bound"].max_segments for batch in read} == {1}
    assert all(int(np.asarray(batch["segments"]).max()) == 1 for batch in read)


def tiny_backbone() -> CausalTransformer:
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=48,
                             max_seq_len=128)


def test_a_looped_backbone_is_found_where_its_run_stores_it_trained_or_frozen_whole():
    """A decision objective's looped backbone (`DecisionObjective.looped`, the tree a plan prices its gathered
    copy over) is found where its run stores it, under `backbone` (`narrow.stored_root`), whether it trains or
    a head-only run holds it frozen whole: where its lookup tables' declarations are read, so a split table is
    priced as read in place, not as a whole copy."""
    import flax.linen as nn
    import jax

    from dew.batch import FROZEN, freeze
    from dew.nn.backbones.decoder_stack import Loop
    from dew.training.narrow import stored_root

    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=LAYOUT.max_len, loop=Loop(2)),
                                  tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT)
    variables = nn.unbox(objective.init(jax.random.key(0)))
    head_only = freeze(variables, lambda path: path[1] == "head")
    assert "backbone" not in head_only["params"]
    for held, collection in ((variables, "params"), (head_only, FROZEN)):
        looped = objective.looped(held)
        assert looped is not None and collection in looped[1]
        assert stored_root(held, looped[1]) == ("backbone",)
