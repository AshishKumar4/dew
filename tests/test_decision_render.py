"""One renderer of decision rows (`dew.decision.renderer`, docs/design/decision-render.md): a row's
chunks encoded piece by piece or whole, each mark's tokens the ones that overlap its characters, a
token across two marks both's; and a published slot release's prompt as a layout value
(`SegmentLayout.state_first_row(segments=...)`), its rows the release's own text and ids (qev/prompt.py at
OneJev 81ce62f, rendered as its engine renders them), its options' spans the lines its runtime pools, its
answer at its last token, and its state cut only where its segments say."""

import json
from pathlib import Path

import pytest

from dew.data.text import HFTokenizer, least_tokens
from dew.decision import Choice
from dew.decision.layout import Specials
from dew.decision.slot_source import SlotSource

QWEN = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
"""Qwen3.5's ChatML template, with its thinking switch, over a tiny vocabulary of bytes and Qwen's
special tokens: no merges, so its ids are the text's bytes and the template's own tokens."""
LAYA = Path(__file__).parent / "fixtures" / "laya" / "tiny" / "tokenizer"
"""Laya's tiny BPE tokenizer, which merges."""
ELEPHANT, ELEPHANT_REVISION = "baselabs/elephant-1", "b3f8a93462fb1051a9de031e94a7ff380e254072"
"""The slot release whose tokenizer spells every one of its labels as one token."""


release = SlotSource.layout


SPECIALS = Specials(begin=None, separator=0, marker=1, marker_text="\x01", pad=0)
STATE = "I was charged twice this month, please refund one of them."
TEAM = Choice("Which team should handle this?", {"billing": "Charges, refunds, invoices",
                                                  "technical": "App or site faults",
                                                  "fraud": "Suspected unauthorised use"})
@pytest.fixture(scope="module")
def qwen() -> HFTokenizer:
    return HFTokenizer(str(QWEN), local_files_only=True)


# Texts a vocabulary splits at seams of every kind: whitespace runs before a word that their last space
# joins (`a   b` cut to `a   `), a letter run and a symbol run no split breaks, characters of several bytes,
# combining marks NFC composes with the letter before them, Hangul jamo it composes into syllables, and an
# added token.
_WORDS = ["billing", "refunds", "a   b", "invoices", "accounts", "careful", "readers", "note", "each",
          "unusual", "pattern", "in", "passwords", "shipping", "returns"]
_FIXTURES = Path(__file__).parent / "fixtures"
_QWEN35 = _FIXTURES / "tokenizers" / "qwen3.5-0.8b"
"""The pinned Qwen3.5-0.8B's tokenizer files, at revision 2fc06364715b of its release (fetched, each pinned by
its sha256)."""
_GEMMA4 = _FIXTURES / "tokenizers" / "gemma-4-e2b"
"""The pinned Gemma 4 E2B's tokenizer.json, at revision 433813a66963 of its release (fetched, pinned by its
sha256): characters under one-for-one replacement, falling back to bytes."""


_BLOCK = "\u2580"
"""A character the merging vocabulary below spells by its bytes alone, E2 96 80."""


def _byte_merges(directory: Path) -> str:
    """Gemma's pipeline (`GemmaTokenizer`: characters, spaces replaced, falling back to bytes) over a
    vocabulary whose merges join byte tokens, up to two `_BLOCK`s' six bytes in one token across the
    characters' seam: two `_BLOCK`s are then one token, though no spelling holds them side by side."""
    from tokenizers import Tokenizer, models

    bytes_ = [f"<0x{byte:02X}>" for byte in range(256)]
    block = ["<0xE2>", "<0x96>", "<0x80>"]
    joined = ["".join(block[:2]), "".join(block), "".join(block) * 2]
    spellings = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", *bytes_, "\u2581",
                 *(chr(code) for code in range(33, 127)), *joined]
    merges = [(block[0], block[1]), (joined[0], block[2]), (joined[1], joined[1])]
    backend = Tokenizer(models.BPE({spelling: at for at, spelling in enumerate(spellings)}, merges,
                                   byte_fallback=True, fuse_unk=True, unk_token="<unk>"))
    backend.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "GemmaTokenizer"}))
    return str(directory)


def test_a_vocabulary_whose_merges_join_byte_tokens_counts_no_more_tokens_than_it_spends(tmp_path):
    """A vocabulary falling back to bytes whose merges join byte tokens across characters (`_byte_merges`: two
    `_BLOCK`s one token) proves no count of the tokens inside a slice past what its encoding spends there:
    600 `_BLOCK`s are 300 tokens, where a count read off its spellings, no spelling holding two `_BLOCK`s side
    by side, finds a token at each of their 599 seams (row 11839: a cut whose count overflows stops its walk
    short of a longer cut that fits)."""
    encoder = HFTokenizer(_byte_merges(tmp_path), local_files_only=True)
    text = _BLOCK * 600
    spent = len(encoder.encode(text, add_special_tokens=False))
    assert spent == 300
    of = least_tokens(encoder)
    assert of is None or of(text)(0, len(text)) <= spent


