"""A mixture of a thousand sources at CPU scale: it compiles, reads and resumes with no cost per
source at each step, its weights are each source's share, and a source that runs out follows its
policy. Each test records what it measured (`record_property`) and prints it."""

import gc
import itertools
import resource
import sys
import threading
import time
import tracemalloc

import numpy as np
import pytest

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline, mix

SOURCES = 1000
RECORDS = 8
BATCH = 16
DOCUMENTS = 128
"""Each packed source's documents (`packed`): more than five times the most the packed tests read of one
source (24, a thousand sources mixed by records), so no step reopens a source, and few enough that hashing
every source's records to name it costs compiling a thousand of them 8 s, not 61 (row 4247)."""
SOURCE_TOKENS = 100_000
"""The tokens each packed source's documents count from, past any of another's (`Documents`)."""
class Counted:
    """A source's records, each saying which source and record it is, and how many reads reach it."""

    reads = 0

    def __init__(self, tag: int, records: int = RECORDS):
        self.tag, self.records = tag, records

    def __repr__(self) -> str:
        return f"Counted(tag={self.tag}, records={self.records})"

    def __len__(self) -> int:
        return self.records

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.records:
            raise IndexError(index)
        Counted.reads += 1
        return {"id": np.int64(self.tag * 1000 + index)}


def sources(count: int = SOURCES, *, repeat: bool = True) -> list[Pipeline]:
    chains = [Pipeline(Memory(Counted(tag)), name=f"source-{tag}") for tag in range(count)]
    return [chain.repeat() for chain in chains] if repeat else chains


def ids(stream, batches: int) -> list[int]:
    return [int(value) for batch in itertools.islice(stream, batches) for value in batch["id"]]


class Documents:
    """A source's token documents, each 3 to 12 tokens of its own, saying which source, document and
    token it is, and how many reads reach them: a packer of 16 tokens a row lays some whole and leaves
    others to the next row."""

    reads = 0

    def __init__(self, tag: int, records: int = RECORDS):
        self.tag, self.records = tag, records

    def __repr__(self) -> str:
        return f"Documents(tag={self.tag}, records={self.records})"

    def __len__(self) -> int:
        return self.records

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.records:
            raise IndexError(index)
        Documents.reads += 1
        length = 3 + (self.tag * 7 + index * 5) % 10
        return {"text": np.arange(length, dtype=np.int32) + self.tag * SOURCE_TOKENS + index * 20}


def packed(count: int, *, by: str = "records", examples: int | None = 10**6):
    """A mix of `count` sources of documents, seeded by records or each next from the source furthest below
    its share of tokens (`by`), packed into rows of 16 tokens by the default packer (first fit), read as a
    stream under the default loading and bounded in examples, which counts each member's examples where its
    rows are delivered (`MEMBERS`): a user's packed mixture, whose packer asks the mix's position before
    every document."""
    # Each source a shard of more documents than the steps a test reads take of it, as a corpus's are: a
    # shard opened again costs its open once (Grain registers each dataset it reads for its statistics,
    # a few blocks it keeps), which the steps between opens do not.
    chains = [Pipeline(Memory(Documents(tag, DOCUMENTS)), name=f"source-{tag}").repeat()
              for tag in range(count)]
    mixed = mix(chains, seed=0) if by == "records" else mix(chains, by="tokens")
    return compile(mixed.pack(16, fields=("text",)).batch(BATCH), read="streamed", examples=examples)


def texts(stream, batches: int) -> list[list[int]]:
    return [np.asarray(batch["text"]).tolist() for batch in itertools.islice(stream, batches)]


def drawn(stream, count: int) -> None:
    """`stream` read until it has given a row of each of its `count` sources, each opened as the mix first
    draws from it: what a step costs once a run has read from every source."""
    left = set(range(count))
    while left:
        for batch in texts(stream, 8):
            left -= {value // SOURCE_TOKENS for row in batch for value in row if value}


@pytest.mark.parametrize("by", ["records", "tokens"])
def test_a_thousand_sources_compile_and_step_without_a_cost_per_source(by, record_property):
    """A user's packed mixture, the default packer and loading (`packed`), steps once it has read from every
    source at no cost per source: a thousand sources' step reads the records it packs and nothing of the
    sources it does not draw, holds the threads ten do (its members read under their share of the
    loading, one after another on the thread that draws from them), and keeps no block a step, and
    compiling them costs memory linear in their count (row 4079: each document's capture asked and copied
    every member's position and counts, and each member's shard read on sixteen threads of its own), its
    steps allocating at their most what ten's do, the positions a document's capture copies among it (row
    4805). A step's time is recorded beside them (`step_ms`), a measurement, not a verdict (A33)."""
    measured = {}
    for count in (10, SOURCES):
        gc.collect()
        tracemalloc.start()
        began = time.perf_counter()
        data = packed(count, by=by)
        built = time.perf_counter() - began
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        stream = data.train(DataPartition())
        try:
            # Traced from the read's start, so what a step frees of what the read held is counted freed: each
            # member's position the mix holds is made again as the member is read (`_MixReads.state`), the
            # same bytes in place of its last, which a trace begun after it would count as the step's own.
            tracemalloc.start()
            drawn(stream, count)
            Documents.reads = 0
            # What a window of steps allocates at its most past what the read held as it began, the positions
            # each document's capture takes among it (row 4805: a capture of every member's position a
            # document cost the members' count).
            gc.collect()
            held = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            began = time.perf_counter()
            texts(stream, 64)
            stepped = (time.perf_counter() - began) / 64
            allocated = tracemalloc.get_traced_memory()[1] - held
            tracemalloc.stop()
            reads = Documents.reads
            # What steps keep, counted between two counts past the first window: a buffer it sized once
            # is in both, and whatever a step keeps grows with the steps between them.
            blocks = []
            for _ in range(2):
                texts(stream, 64)
                gc.collect()
                blocks.append(sys.getallocatedblocks())
            kept = (blocks[1] - blocks[0]) / 64
            threads = threading.active_count()
        finally:
            stream.close()
        measured[count] = {"compile_s": built, "compile_peak_mib": peak / 2**20, "step_ms": 1e3 * stepped,
                           "reads_per_step": reads / 64, "threads": threads, "blocks_kept_per_step": kept,
                           "step_peak_kib": allocated / 2**10}
        record_property(f"sources_{count}", measured[count])
        print(f"sources={count}", measured[count])
    few, many = measured[10], measured[SOURCES]
    assert many["reads_per_step"] < 2 * few["reads_per_step"], measured
    assert many["threads"] <= few["threads"], measured
    assert many["blocks_kept_per_step"] < 1, measured
    assert many["step_peak_kib"] < 2 * few["step_peak_kib"], measured
    record_property("rss_mib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    print("rss_mib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


