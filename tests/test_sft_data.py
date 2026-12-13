"""The SFT data path: chat rendering, the packed role column, and refusals.

`render_conversation` must produce TRL's ids and TRL's assistant mask for the
same template and conversation. The reference is tests/fixtures/rl/chat.npz,
written by tools/parity_chat.py from TRL 1.12's SFT path with
`assistant_only_loss=True` on the tiny tokenizer under
tests/fixtures/tokenizers/tiny-chat. `Chat` packs those roles beside
the ids, and the packer and chunker keep the four per-token fields aligned.
"""

from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

from dew.batch import DOCUMENTS_FIELD
from dew.data import Files, Loading, presets
from dew.data.chat import ROLES_KEY, Conversation, render_conversation
from dew.data.compile import compile
from dew.data.dataset import DataPartition

TOKENIZER = Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-chat"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rl" / "chat.npz"

SYSTEM = "Be brief."
SHORT = [
    {"role": "user", "content": "What is two plus two?"},
    {"role": "assistant", "content": "Two plus two is four."},
]
MEDIUM = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Name a color."},
    {"role": "assistant", "content": "Blue."},
]
LONG = [
    {"role": "user", "content": "Count to three."},
    {"role": "assistant", "content": "One two three."},
    {"role": "user", "content": "Again."},
    {"role": "assistant", "content": "One two three."},
]
# Rendered lengths under the fixture tokenizer: 37, 53 and 72 tokens. The
# exact-bin test below packs them into windows of 96, so a length change
# re-derives its bins and this triple is asserted there, not here.


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURE, allow_pickle=True))


def write_parquet(path, conversations):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"prompt": conversations}), path / "chat.parquet")
    return str(path / "chat.parquet")


def render(tokenizer, conversation):
    return render_conversation(tokenizer, Conversation.parse(conversation), "tiny-chat")


# --- parity against TRL ----------------------------------------------------


# --- packing -----------------------------------------------------------------

def packed(path, *, window, bins, batch, read="memory", loading=None, records=None, tokenizer=TOKENIZER,
           **settings):
    """The conversations at `path` packed by the sft preset into `window`-token rows, `bins` open, by
    its other `settings`, as a run reads them in batches of `batch`, and validating on the first
    `records` rows they pack, rendered by the tokenizer saved at `tokenizer`."""
    def rows(**options):
        return Files(path).pipe(presets.sft, str(tokenizer), seq_len=window - 1, bins=bins, **settings,
                                **options)

    order = rows(batch=None).shuffle(0, window=64 if read == "streamed" else None).repeat()
    return compile(order.batch(batch), validation=rows(batch=batch, records=records), read=read,
                   loading=loading or Loading(workers=0))


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_packed_sft_batch_keeps_ids_roles_and_documents_aligned(tmp_path, tokenizer, read):
    """Ids, roles, segment ids and positions pack together, by the memory read's planner or
    Grain's packer as rows stream; the bins hold whole conversations first-fit, padding
    reads segment 0 and role 0; a numbered pack names each row's conversations."""
    window = 96
    path = write_parquet(tmp_path, [SHORT, MEDIUM, LONG])
    rendered = [render(tokenizer, conversation) for conversation in (SHORT, MEDIUM, LONG)]
    assert [len(ids) for ids, _ in rendered] == [37, 53, 72], (
        "the fixture tokenizer changed; re-derive the bins below")
    (a_ids, a_roles), (b_ids, b_roles), (c_ids, c_roles) = rendered

    data = packed(path, window=window, bins=2, batch=2, read=read, records=8, long="chunk")
    assert data.val is not None
    batches = list(data.val(DataPartition()))
    assert len(batches) == 1
    batch = batches[0]

    assert set(batch) == {"text", ROLES_KEY, "text_coordinates"}, (
        "one Coordinates value serves every aligned field")
    assert batch["text"].shape == (2, window)
    assert batch[ROLES_KEY].shape == (2, window)
    assert batch["text"].dtype == np.int32 and batch[ROLES_KEY].dtype == np.int8
    # First fit packs 37 + 53 into the first window and 72 into the second.
    np.testing.assert_array_equal(batch["text"][0], np.concatenate([a_ids, b_ids, np.zeros(6)]))
    np.testing.assert_array_equal(batch[ROLES_KEY][0],
                                  np.concatenate([a_roles, b_roles, np.zeros(6)]))
    np.testing.assert_array_equal(batch["text_coordinates"].segments[0],
                                  [1] * 37 + [2] * 53 + [0] * 6)
    np.testing.assert_array_equal(batch["text_coordinates"].positions[0],
                                  list(range(37)) + list(range(53)) + [0] * 6)
    np.testing.assert_array_equal(batch["text"][1], np.concatenate([c_ids, np.zeros(24)]))
    np.testing.assert_array_equal(batch[ROLES_KEY][1], np.concatenate([c_roles, np.zeros(24)]))
    np.testing.assert_array_equal(batch["text_coordinates"].segments[1], [1] * 72 + [0] * 24)
    np.testing.assert_array_equal(batch["text_coordinates"].positions[1], list(range(72)) + [0] * 24)

    # Numbered (a refinement term's packing), each row names its conversations by their place in the
    # source, a truncating read's as a chunking one's, its rows packed alike.
    named = packed(path, window=window, bins=2, batch=2, read=read, records=8, long="truncate", numbered=True)
    assert named.val is not None
    row_ids = next(iter(named.val(DataPartition())))
    np.testing.assert_array_equal(row_ids["text"], batch["text"])
    assert [[(int(high) << 32) | int(low) for high, low in row if high >= 0]
            for row in np.asarray(row_ids[DOCUMENTS_FIELD])] == [[0, 1], [2]]
