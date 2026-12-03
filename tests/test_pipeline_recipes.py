"""Preset encodings against the frozen pre-migration loader behavior."""

import itertools

import numpy as np

from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)


def test_chat_default_chunks_and_preserves_later_assistant_tokens_that_truncation_cuts():
    """A long conversation is chunked by default (post-training P37), keeping every turn, where an
    explicit `long="truncate"` cuts the later assistant tokens away."""
    rows = Memory([{"messages": [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "hello " * 20}]}] * 8)

    def loaded(**options):
        chain = rows.pipe(presets.sft, "tests/fixtures/tokenizers/tiny-chat", seq_len=15, batch=None, bins=8,
                          **options)
        return compile(chain.shuffle(0).repeat().batch(1), read="memory", loading=READ)

    truncated, chunked = loaded(long="truncate"), loaded()
    assert chunked.records > truncated.records
    reader = chunked.train(DataPartition())
    assert any(np.any(batch["text_roles"] == 3) for batch in itertools.islice(reader, chunked.records))
    reader.close()
