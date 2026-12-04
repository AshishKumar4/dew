"""Hugging Face decoders whose layers are not all attention: Gemma 4's per-layer
inputs and shared KV, Qwen3.5's and Qwen3-Next's gated delta nets, and Gemma
3n's AltUp copies, each against transformers' logits (see test_hf_decoders).
"""

from pathlib import Path

import pytest
from interop_support import assert_decodes_as_it_scores
from model_support import attending

from dew.interop import Pretrained

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"
DECODE_SEEDS = {"qwen35": 8, "qwen3_next": 32, "gemma3n": 64}
"""Each checkpoint's declared check-1 seeds for its cached decode against its parallel forward, sized by
`seeds_for` on armada; Qwen3-Next's and Gemma 3n's (over two rows) on an EPYC 7713, the level that needs
most, beside a 9684X."""

# --------------------------------------------------------------------------
# Qwen3-Next: the Qwen3.5 hybrid with fused delta net projections and MoE
# --------------------------------------------------------------------------

QWEN3_NEXT = FIXTURES / "qwen3-next-tiny"


"""The prediction depth's declared check-1 seeds against the published composition, sized by `seeds_for`
on armada paired with Dew's arm (`dew_fn`, 256 in 45 s): the reference compared with itself does not
resolve PARITY within 512 seeds."""


# ---------------------------------------------------------------------------
# Gemma 3n: AltUp's residual copies, LAuReL, activation sparsity, per-layer widths
# ---------------------------------------------------------------------------

GEMMA3N = FIXTURES / "gemma3n-tiny"


DECODED = {"qwen3_next": (QWEN3_NEXT, 4), "gemma3n": (GEMMA3N, 1)}
"""Each checkpoint whose cached decode rides a state of its own, and its prefill's tokens: Qwen3-Next's fused
delta net's conv and recurrent states, Gemma 3n's stream of copies through its KV cache."""


@attending("reference")
@pytest.mark.parametrize("name", sorted(DECODED))
def test_a_checkpoint_decodes_through_its_cache_as_it_scores_in_parallel(name):
    """A checkpoint's state through its decode cache (`DECODED`): a prefill and single-token steps on par
    with the parallel forward at each step's width from float64 over drawn rows that clear its selections,
    Qwen3-Next's routing, Gemma 3n's gaussian top-k (check 1, ledger 2739)."""
    fixture, prefill = DECODED[name]
    assert_decodes_as_it_scores(Pretrained.load(fixture, dtype="float32", max_seq_len=16), f"{name} decode",
                                seeds=DECODE_SEEDS[name], prefill=prefill, length=12, salt=0x2739)
