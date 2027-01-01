"""Record boundaries through packing, batching, encodings and threaded orders."""

import contextlib
import dataclasses
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grain.python as grain
import numpy as np
import pytest

from dew.batch import VALID_ROWS
from dew.data import Loading, Memory, presets, prompts
from dew.data.compile import compile, iterate
from dew.data.dataset import DataPartition
from dew.data.ordering import BlockShuffle

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)


@dataclasses.dataclass(frozen=True)
class InspectObjects:
    def __call__(self, batch):
        expected = batch["id"].tolist()
        assert batch["caption"].shape == (len(expected),)
        assert batch["caption"].tolist() == [f"image {index}" for index in expected]
        assert batch["messages"] == [[{"role": "user", "content": str(index)}] * (index + 1)
                                     for index in expected]
        assert batch["tools"] == [{"names": [f"tool {index}"]} for index in expected]
        assert isinstance(batch["objects"], list)
        for held, index in zip(batch["objects"], expected, strict=True):
            np.testing.assert_array_equal(held, np.array([{"index": index}], dtype=object))
        np.testing.assert_array_equal(batch["nested"]["pixels"],
                                      np.asarray([[index, index + 1] for index in expected], np.float32))
        np.testing.assert_array_equal(batch["image"],
                                      np.stack([np.full((2, 2, 3), index, np.uint8) for index in expected]))
        mask = {VALID_ROWS: batch[VALID_ROWS]} if VALID_ROWS in batch else {}
        return {"id": batch["id"], "pixels": batch["nested"]["pixels"], "image": batch["image"], **mask}


def object_records(count):
    return [{"id": np.int32(index), "caption": f"image {index}",
             "image": np.full((2, 2, 3), index, np.uint8),
             "messages": [{"role": "user", "content": str(index)}] * (index + 1),
             "tools": {"names": [f"tool {index}"]},
             "objects": np.array([{"index": index}], dtype=object),
             "nested": {"pixels": np.asarray([index, index + 1], np.float32)}} for index in range(count)]


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
@pytest.mark.parametrize("preset", [False, True])
def test_batch_keeps_ragged_object_columns_for_host_steps_and_resumes(read, preset):
    """Host work sees whole object records beside stacked numeric arrays."""
    stored = Memory(object_records(4)).repeat()
    chain = stored.pipe(presets.images, 2, batch=2) if preset else stored.batch(2)
    data = compile(chain.map(InspectObjects()), read=read, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as reader:
        first = next(reader)
        saved = reader.get_state()
        expected = next(reader)
        np.testing.assert_array_equal(first["id"], [0, 1])
        np.testing.assert_array_equal(expected["id"], [2, 3])
    with contextlib.closing(data.train(DataPartition())) as resumed:
        resumed.set_state(saved)
        restored = next(resumed)
        for name, values in expected.items():
            np.testing.assert_array_equal(restored[name], values)


@pytest.mark.parametrize("library", ["torch", "hf"])
def test_provider_rows_keep_their_identity_and_every_named_column(library):
    if library == "torch":
        import torch

        from dew.data import from_torch

        dataset = torch.utils.data.TensorDataset(torch.tensor([1, 2]), torch.tensor([10, 20]))
        rows = from_torch(dataset, fields=("x", "y"), identity="pairs").records("memory")
        assert [(int(row["x"]), int(row["y"])) for row in rows] == [(1, 10), (2, 20)]
        with pytest.raises(ValueError):
            from_torch(dataset, fields=("x", "x"), identity="pairs").records("memory")
    else:
        from datasets import IterableDataset

        from dew.data import from_hf

        dataset = IterableDataset.from_generator(lambda: iter([{"x": 1}, {"x": 2}]))
        data = compile(from_hf(dataset, identity="rows@1").repeat(1).batch(2), read="streamed", loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            assert next(stream)["x"].tolist() == [1, 2]
        with pytest.raises(ValueError):
            from_hf(dataset, identity="")


def test_ramped_batches_keep_object_columns_and_restore_their_row_order():
    """A batch ramp slices and joins records, not the contents of object columns."""
    from dew.data.dataset import Stage
    from dew.data.ramp import RampedStream

    data = compile(Memory(object_records(8)).repeat().batch(4), read="indexed", loading=READ)
    stages = (Stage(batch=2, records=0), Stage(batch=4, records=4))
    with contextlib.closing(RampedStream(data.train(DataPartition()), stages, DataPartition())) as reader:
        first = InspectObjects()(next(reader))
        second = InspectObjects()(next(reader))
        saved = reader.get_state()
        expected = InspectObjects()(next(reader))
        np.testing.assert_array_equal(first["id"], [0, 1])
        np.testing.assert_array_equal(second["id"], [2, 3])
        np.testing.assert_array_equal(expected["id"], [4, 5, 6, 7])
    with contextlib.closing(RampedStream(data.train(DataPartition()), stages, DataPartition())) as resumed:
        resumed.set_state(saved)
        actual = InspectObjects()(next(resumed))
        for name, values in expected.items():
            np.testing.assert_array_equal(actual[name], values)


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_prompt_encoding_passes_unread_catalog_fields_through(read):
    """Prompt padding and reward encoding leave catalog and routing fields intact, and a row's
    `ability` also reaches the reward inside its `extra_info` (P92)."""
    originals = [{"id": index, "prompt": [index + 1, index + 2], "data_source": "rule",
                  "reward_model": {"ground_truth": str(index)}, "extra_info": {"split": "train"},
                  "ability": "math", "agent_name": "solver", "catalog": {"tags": [str(index)]}}
                 for index in range(3)]
    rows = list(iterate(Memory(originals).filter_map(prompts.encode("byte", max_prompt_len=4)),
                        read=read, loading=READ))
    assert len(rows) == len(originals)
    for row, original in zip(rows, originals, strict=True):
        for name in ("id", "ability", "agent_name", "catalog"):
            assert row[name] == original[name]
        assert "reward_model" not in row
        np.testing.assert_array_equal(row["prompt"], [0, 0, *original["prompt"]])
        assert int(row["prompt_length"]) == 2
        for name, expected in (("data_source", "rule"), ("ground_truth", str(original["id"])),
                               ("extra_info", '{"ability": "math", "split": "train"}')):
            assert bytes(row[name][row[name] != 0].astype(np.uint8)).decode() == expected


def yield_reader_threads(frame, event, argument):
    """Open scheduling points throughout real indexed reads, without replacing their code."""
    time.sleep(0)
    return yield_reader_threads


def test_threaded_block_shuffle_matches_serial_epochs_and_pickles():
    """Concurrent reads across three tiny epochs keep each deterministic shard order."""
    total, epochs = 6, 3
    rows = grain.MapDataset.source([{"id": np.int32(index)} for index in range(total)]).repeat(epochs)
    indices = np.random.default_rng(7).integers(0, total * epochs, 500).tolist()
    serial = BlockShuffle(rows, (1, 2, 3), 2, 11)
    expected = [serial[index]["id"] for index in indices]
    blocked = BlockShuffle(rows, (1, 2, 3), 2, 11)
    previous = sys.getswitchinterval()
    previous_trace = threading.gettrace()
    sys.setswitchinterval(1e-6)
    threading.settrace(yield_reader_threads)
    try:
        with ThreadPoolExecutor(max_workers=32) as readers:
            actual = [row["id"] for row in readers.map(blocked.__getitem__, indices)]
    finally:
        sys.setswitchinterval(previous)
        threading.settrace(previous_trace)
    np.testing.assert_array_equal(actual, expected)
    restored = pickle.loads(pickle.dumps(blocked))
    np.testing.assert_array_equal([restored[index]["id"] for index in indices], expected)
