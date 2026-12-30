"""The same run on one host or many. Grain workers re-execute this module by file path."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from jax.experimental import multihost_utils
from matrix_support import MATRIX_RECORDS, matrix_prefix, published_matrix
from pool_evaluation import EVALUATION_MODES
from pool_records import (
    BATCH,
    RES,
    batch_records,
    elastic_loader,
    indexed_loader,
    mounted_loader,
    online_loader,
    online_pipeline,
    replicated_loader,
)
from process_support import (
    an_interrupt_at,
    compiled_while,
    grid_refusals,
    placement_axes,
    refusal,
    serve_mode,
    split_by,
    worker_parser,
)
from rl_support import pooled_rollout, rollout_prompts

from dew.data import Loading, Phase, Tokens, phases
from dew.data.dataset import DataPartition, Loader
from dew.distributed.batches import shard_batch
from dew.inference.images import Images
from dew.telemetry.records import RECORD_TYPES, EvaluationFailed
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.evaluation import Evaluation

# The test model's parameters are far below the production shard threshold, so
# the threshold is lowered; at the production value fsdp > 1 would replicate
# every parameter.
TINY = 256
SHARDED = TrainerAdvanced(layout=Layout(min_shard=TINY))


def global_images(count: int = BATCH) -> np.ndarray:
    """The global batch every topology trains on, in the range data arrives in."""
    return np.random.default_rng(0).integers(0, 256, size=(count, RES, RES, 3)).astype(np.uint8)


def row_marked_batch(count: int = BATCH) -> np.ndarray:
    """A global batch whose row i is filled with i.

    Which rows of the global batch reached which process's devices is otherwise
    only visible in the loss.
    """
    return np.stack([np.full((RES, RES, 3), row, np.uint8) for row in range(count)])


def checkpoint_dir(base: str | Path, name: str) -> Path:
    """Where a run named by one word keeps its checkpoints."""
    return Path(base) / name


def make_objective():
    """A deterministic DiT. Import it only after joining the pool, before any JAX device query."""
    from diffusion_support import DeterministicObjective

    from dew.artifacts import Representations

    class Reconstruction(DeterministicObjective):
        def evaluate(self, params, batch, step):
            # The validation split here is a token split whose contents the
            # objective has no use for: what the pass exercises is its length.
            return Representations(features=jnp.zeros((1, 1)), labels=jnp.zeros((1,), jnp.int32))

    return Reconstruction()


def build_trainer(name, checkpoint_base, fsdp=1, tracker=None, local_dir=None,
                  local_every=None, codec=None):
    """The trainer a recipe would build, at the smallest size that still shards, its checkpoints coded by
    `codec` where given (`dew.checkpoints.PlaneCodec`)."""
    return Trainer(
        make_objective(), optax.adam(1e-3), key=jax.random.key(0),
        mesh=MeshSpec(fsdp=fsdp), advanced=SHARDED,
        checkpoints=Checkpoints(str(checkpoint_dir(checkpoint_base, name)), keep=4,
                                local_directory=local_dir, local_every=local_every, codec=codec),
        tracker=tracker)


class LossRecorder:
    def __init__(self):
        self.losses = []

    def log(self, scalars, step):
        if "train/loss" in scalars:
            self.losses.append(scalars["train/loss"])

    def artifact(self, value, step):
        pass


class ScoreRecorder(LossRecorder):
    """Keeps the validation scores, the artifacts a pass produced and the evaluations the run went on past
    (`EvaluationFailed`, each its error and traceback)."""
    def __init__(self):
        super().__init__()
        self.scores: dict = {}
        self.drawn: list = []
        self.failed: list = []

    def log(self, scalars, step):
        super().log(scalars, step)
        self.scores.update({name: float(value) for name, value in scalars.items()
                            if name.startswith("val/")})

    def artifact(self, value, step):
        if isinstance(value, EvaluationFailed):
            self.failed.append(f"{value.phase} at {value.step}: {value.traceback}")
        if isinstance(value, RECORD_TYPES):
            return
        images = getattr(value, "images", None)
        self.drawn.append({"type": type(value).__name__,
                           "shape": [] if images is None else list(np.shape(images)),
                           "captions": list(getattr(value, "captions", ()))})


def jepa_objective():
    """The smallest real JEPA: an encoder, a predictor and one target block."""
    from dew.inputs import Field
    from dew.nn.backbones.jepa import JepaPredictor
    from dew.objectives.jepa import JepaEncoder, JepaObjective, MultiBlockMask

    patch = 2
    grid = (RES // patch, RES // patch)
    return JepaObjective(
        JepaEncoder(patch_size=patch, emb_features=32, num_layers=1, num_heads=2, mlp_ratio=1),
        JepaPredictor(grid=grid, emb_features=32, predictor_features=16,
                      num_layers=1, num_heads=2, mlp_ratio=1),
        MultiBlockMask.for_grid(grid, num_targets=1, scale=(0.2, 0.5)),
        sample=Field("image", (RES, RES, 3)))


def as_numpy(tree):
    """Gather distributed arrays tiled, preserving their shape. Local arrays need no gather."""
    tree = jax.tree.map(lambda leaf: jax.random.key_data(leaf)
                        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                        else leaf, tree)
    if jax.process_count() == 1:
        return jax.tree.map(np.asarray, tree)
    return multihost_utils.process_allgather(tree, tiled=True)


class BlockUntilKilled:
    """Stop in the next batch read after exactly `limit` batches. The parent kills the pool
    between checkpoints, or the read times out and fails the test."""
    def __init__(self, loader, limit: int, timeout: float = 300.0):
        self._iterator = iter(loader)
        self._limit = limit
        self._timeout = timeout
        self.handed = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.handed >= self._limit:
            threading.Event().wait(self._timeout)
            raise RuntimeError(f"alive {self._timeout}s after handing out {self.handed} batches")
        batch = next(self._iterator)
        self.handed += 1
        return batch

    def get_state(self):
        return self._iterator.get_state()

    def set_state(self, state):
        self._iterator.set_state(state)


def blocked(checkpoints, source: BlockUntilKilled, step: int, channel: Path):
    """An observer's call that, at `step`, the one whose batch is the source's last, waits for the
    run's checkpoint writes to land and then tells the parent through `channel` (a FIFO it reads)
    how many batches the source handed out: the moment the run is blocked mid-epoch with its
    checkpoints on disk, for the parent to kill it at, with no file to poll."""
    def call(state):
        if int(as_numpy(state.step)) == step:
            checkpoints.wait()
            with open(channel, "w") as told:
                told.write(str(source.handed))
    return call


def sharding_facts(params) -> dict:
    """The layout the parameters actually landed in."""
    leaves = jax.tree.leaves(params)
    return {
        "leaves": len(leaves),
        "split_by": split_by(leaves),
        "device_counts": sorted({len(leaf.sharding.device_set) for leaf in leaves}),
        "fully_addressable": sorted({bool(leaf.is_fully_addressable) for leaf in leaves}),
    }


def params_dict(params) -> dict:
    """Parameter leaves keyed by their path in the tree, as plain arrays."""
    flat, _ = jax.tree_util.tree_flatten_with_path(params)
    return as_numpy({jax.tree_util.keystr(keys): leaf for keys, leaf in flat})


def dump_params(path: Path, params) -> None:
    np.savez(path, **params_dict(params))


def mode_topology(args) -> dict:
    from dew.communicators import CommunicatorRoom
    from dew.training import runtime
    from dew.training.memory import fits_everywhere

    runtime.ready_process()  # A fit readies the process again after prepare_process joined the pool.
    if args.processes == 4 and args.process_id >= 2:
        # The two high ranks reload on their own before all four vote on the same training step.
        from held_rows_worker import reloaded

        assert reloaded(pooled=True, ranks=(2, 3))
    errors = []

    def sibling():
        if args.process_id == 1:
            raise CommunicatorRoom("extra collective", {0: 64}, {0: 32})
        return 32

    admitted = [fits_everywhere(read, errors)[0] for read in (lambda: 8, sibling, lambda: 4)]
    mesh = MeshSpec(fsdp=args.fsdp_size).build()
    rows = BATCH // args.processes
    local = row_marked_batch()[args.process_id * rows:(args.process_id + 1) * rows]
    sharded = shard_batch(mesh, {"image": local})["image"]
    size = rows * (1 << 17)
    storage = np.empty(size * 4 + 63, np.uint8)
    offset = -storage.ctypes.data % 64
    source = storage[offset:offset + size * 4].view(np.float32).reshape(rows, -1)
    source[:] = np.arange(args.process_id * rows, (args.process_id + 1) * rows)[:, None]
    owned = shard_batch(mesh, {"tokens": source})["tokens"]
    owned.block_until_ready()
    aliases_reader = any(np.shares_memory(np.asarray(shard.data), source)
                         for shard in owned.addressable_shards)
    source.fill(-1)
    return {
        "process_index": jax.process_index(),
        "process_count": jax.process_count(),
        "device_count": jax.device_count(),
        "local_device_count": jax.local_device_count(),
        "mesh_shape": {axis: int(size) for axis, size in mesh.shape.items()},
        "mesh_devices": int(mesh.devices.size),
        "mesh_process_indices": sorted(
            {int(device.process_index) for device in mesh.devices.flatten()}),
        "batch_shape": list(sharded.shape),
        "addressable_shards": len(sharded.addressable_shards),
        "local_rows": sorted(
            {int(value) for shard in sharded.addressable_shards
             for value in np.asarray(shard.data)[:, 0, 0, 0]}),
        "aliases_reader": aliases_reader,
        "preserved_rows": sorted({int(value) for shard in owned.addressable_shards
                                  for value in np.asarray(shard.data)[:, 0]}),
        "run_timestamp": runtime.run_timestamp(), "cached": jax.config.jax_enable_compilation_cache,
        "fits": admitted, "refusals": len(errors),
        "own_clock": datetime.now().strftime("%Y-%m-%d_%H:%M:%S"),
        "grid_refusals": grid_refusals(mesh),
    }


def token_data(args, *, packed: bool, loading: Loading) -> Loader:
    """Build training and held-out windows over the same committed token store."""
    from dew.data import presets
    from dew.data.compile import compile
    from dew.data.sources.tokens import TokenFiles

    def held(store):
        if packed:
            return store.pipe(presets.lm, None, seq_len=args.seq_len, batch=BATCH)
        return store.pipe(presets.token_windows, seq_len=args.seq_len, batch=BATCH)

    store = TokenFiles(args.tokens)
    # Packed in the store's order and ordered after, so the pack is one plan over the whole store
    # (`PackedSource`) whose windows the processes share; windows read by index are ordered first.
    train = (store.pipe(presets.lm, None, seq_len=args.seq_len, batch=None).shuffle(0).repeat().batch(BATCH)
             if packed else store.shuffle(0).repeat().pipe(presets.token_windows, seq_len=args.seq_len,
                                                            batch=BATCH))
    validation = None if args.held_tokens is None else held(TokenFiles(args.held_tokens))
    return compile(train, validation=validation, read="memory", loading=loading)


def mode_data(args, *, packed=False) -> dict:
    """Identify token-ramp records by their first token, packed documents by their nonzero tokens."""
    loading = (Loading(workers=args.workers, worker_buffer=1) if packed else
               Loading(workers=args.workers, threads=1, read_buffer=8, worker_buffer=1))
    data = token_data(args, packed=packed, loading=loading)
    partition = DataPartition.of(MeshSpec().build())
    assert data.val is not None
    records, documents, count = [], set(), 0
    for batch in data.val(partition):
        text = np.asarray(batch["text"])
        if packed:
            documents.update(int(value) for value in text[text > 0])
            count += len(text)
        else:
            records.extend(int(row[0]) // args.seq_len for row in text)
            count += 1
    report = {"process_index": jax.process_index(), "local_batch_size": partition.rows(data.batch)}
    if packed:
        return {**report, "documents": sorted(documents), "windows": count}
    return {**report, "records": records, "batches": count, "global_batch_size": data.batch,
            "train_len": data.records}


def mode_online_data(args) -> dict:
    """One pass of records fetched from the pool's server, each process fetching its share of the shuffled
    catalog (`online_pipeline`) to its end: the records it read, by the image each url's bytes hold."""
    from dew.data.compile import compile

    data = compile(online_pipeline(args.records, args.online, shared=True, epochs=1).batch(BATCH), seed=0,
                   loading=Loading(workers=args.workers, threads=2, read_buffer=8, worker_buffer=2))
    partition = DataPartition.of(MeshSpec().build())
    stream = data.train(partition)
    try:
        records = [record for batch in stream for record in batch_records(batch)]
    finally:
        stream.close()
    return {"process_index": jax.process_index(), "records": records}


def token_trainer(name, checkpoint_base, fsdp: int, seq_len: int, **options):
    """A small decoder over token windows, with checkpoints, as a recipe
    would build it.

    Plain SGD, because what a resume test compares is which records trained
    the weights: an update proportional to the gradient carries a difference
    of one part in ten million as a difference of one part in ten million,
    where Adam divides a near-zero gradient by its own near-zero second
    moment and turns the same reassociation into a visible step.
    """
    from dew.objectives.lm import LMObjective
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=32,
                         num_layers=2, num_heads=4, num_kv_heads=2, mlp_features=64,
                         max_seq_len=seq_len)
    return Trainer(
        LMObjective(model, seq_len), optax.sgd(0.1), key=jax.random.key(0),
        mesh=MeshSpec(fsdp=fsdp), advanced=SHARDED,
        **{"checkpoints": Checkpoints(str(checkpoint_dir(checkpoint_base, name)), keep=4), **options})


class Recording:
    """A training stream with the windows it hands over recorded.

    The position is the stream's own, forwarded, so a run over this
    checkpoints and resumes exactly as it would without it.
    """
    def __init__(self, source, seen: list):
        self._source, self._seen = source, seen

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self._source)
        self._seen.append([[int(value) for value in row]
                           for row in np.asarray(batch["text"])])
        return batch

    def get_state(self):
        return self._source.get_state()

    def set_state(self, state):
        self._source.set_state(state)

    def close(self):
        self._source.close()


def mode_reads(args) -> dict:
    """A field no step reads stays on the host in a pool too: the mask the step
    publishes under its placed batch's signature is the one placement finds,
    though each process places a share of the rows."""
    from dew.distributed.batches import batch_signature
    from dew.training.distributed import step_reads

    mesh = MeshSpec().build()
    rows = len(mesh.local_devices)
    batch = {"x": np.ones((rows, 3), np.float32), "unused": np.arange(rows)}
    first = shard_batch(mesh, batch)
    # A step's arguments as the trainer's: the moving state, the frozen tree, then the batch.
    step = jax.jit(lambda state, frozen, batch: state + frozen + jnp.sum(batch["x"]))
    compiled = step.lower(jnp.zeros(()), jnp.zeros(()), first).compile()
    signature = batch_signature(first)
    mask = step_reads(compiled, signature)
    placed = shard_batch(mesh, batch, lambda host, placed: mask if placed == signature else None)
    return {"read_differs_from_placed": batch_signature(batch) != batch_signature(first),
            "unused_on_host": isinstance(placed["unused"], np.ndarray),
            "unused_shape": list(np.shape(placed["unused"])),
            "x_placed": isinstance(placed["x"], jax.Array),
            "sum": float(compiled(jnp.zeros(()), jnp.zeros(()), placed))}


POOL_PLACED_ROWS = {
    "the bank's mesh": ("every", "every"), "its devices reversed": ("every", "reversed"),
    "its devices, another shape": ("every", "rows of four"),
    "other devices, one shape": ("first a host", "second a host"),
    "two a host onto four a host": ("two a host", "every"),
    "four a host onto two a host": ("every", "last two"),
    "two a host onto the other host's": ("two a host", "the other host's last two")}
"""Where a pool's fit placed a frozen model's rows and where the bank a start holds them in lies, by the
meshes `mode_placed_bank` names over two processes of four devices each: on one mesh, on the same devices in
another order or shape, on other devices of one shape, and of others (the new fit's four a host reading the
old fit's two, the reverse, and rows whose region another host holds)."""


def mode_placed_bank(args) -> dict:
    """A frozen model's layers a pool's fit placed, global arrays each process holds its own shards of,
    stacked into the bank a run's start holds them in (`execution.host_bank`), wherever the two lie
    (`POOL_PLACED_ROWS`): every process's shards of the bank its layers' rows, in order, at the bank's
    placement (rows 19755, 19761, 19766); the same of layers a placed run left every other one in host
    memory (`mixed`), and, at a bank stacked by stage (`stage-led`), of a layer a host source holds beside
    placed ones in either memory (row 20834: a held tree's, read whole on each host, which holds none whole,
    and moved to every stage's devices)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.training.execution import host_bank

    held = [[device for device in jax.devices() if device.process_index == index]
            for index in range(jax.process_count())]
    every = [device for devices in held for device in devices]
    meshes = {
        "every": Mesh(np.asarray(every), ("fsdp",)), "reversed": Mesh(np.asarray(every[::-1]), ("fsdp",)),
        "rows of four": Mesh(np.asarray(every).reshape(4, -1), ("fsdp", "r")),
        "first a host": Mesh(np.asarray([devices[0] for devices in held]), ("fsdp",)),
        "second a host": Mesh(np.asarray([devices[1] for devices in held]), ("fsdp",)),
        "two a host": Mesh(np.asarray([device for devices in held for device in devices[:2]]), ("fsdp",)),
        "last two": Mesh(np.asarray([device for devices in held for device in devices[2:]]), ("fsdp",)),
        "the other host's last two": Mesh(np.asarray([device for devices in held[::-1]
                                                      for device in devices[2:]]), ("fsdp",))}
    layers = [np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + 100 * layer for layer in range(3)]
    whole = np.stack(layers)
    def banked(rows_on: str, bank_on: str, *, mixed: bool) -> dict:
        placed = NamedSharding(meshes[rows_on], PartitionSpec("fsdp"))
        rows = [jax.make_array_from_callback(
                    layer.shape, placed.with_memory_kind("pinned_host") if mixed and number % 2 else placed,
                    lambda index, layer=layer: layer[index])
                for number, layer in enumerate(layers)]
        target = NamedSharding(meshes[bank_on], PartitionSpec(None, "fsdp"))
        stacked: set[int] = set()
        bank = host_bank(rows, target, stacked)
        return {"rows_addressable": rows[0].is_fully_addressable, "placed": bank.sharding == target,
                "stacked": id(bank) in stacked,
                "shards": [bool(np.array_equal(np.asarray(shard.data), whole[shard.index]))
                           for shard in bank.addressable_shards]}

    report = {name: {**banked(*on, mixed=False), "mixed": banked(*on, mixed=True)}
              for name, on in POOL_PLACED_ROWS.items()}
    # Four layers banked two a stage, each stage one host's devices: the first a host array, the rest placed
    # over both hosts, the third in host memory.
    staged = [np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + 100 * layer for layer in range(4)]
    placed = NamedSharding(meshes["every"], PartitionSpec("fsdp"))
    rows = [staged[0], *(jax.make_array_from_callback(
        layer.shape, placed.with_memory_kind("pinned_host") if number == 2 else placed,
        lambda index, layer=layer: layer[index]) for number, layer in enumerate(staged) if number)]
    target = NamedSharding(Mesh(np.asarray(every).reshape(2, -1), ("stage", "fsdp")),
                           PartitionSpec("stage", "fsdp"))
    stacked: set[int] = set()
    bank = host_bank(rows, target, stacked)
    whole_staged = np.stack(staged)
    report["stage-led"] = {"placed": bank.sharding == target, "stacked": id(bank) in stacked,
                           "shards": [bool(np.array_equal(np.asarray(shard.data), whole_staged[shard.index]))
                                      for shard in bank.addressable_shards]}
    return report


def mode_packed_fit(args) -> dict:
    """Record packed windows beside the weights they trained. Their cursor is a global count."""
    trainer = token_trainer(args.name, args.run_dir, args.fsdp_size, args.seq_len)
    restored_step, restored = restored_state(trainer)
    data = token_data(args, packed=True, loading=Loading(workers=args.workers, worker_buffer=1))
    seen: list = []
    state = trainer.fit(
        dataclasses.replace(data, train=lambda partition: Recording(data.train(partition), seen)),
        steps=args.steps, log_every=1, checkpoint_every=args.save_every)
    return {**saved_fit(args, trainer, state, restored_step), "process_index": jax.process_index(),
            "restored_dataset_state": restored, "windows": seen[:args.steps - (restored_step or 0)],
            "train_len": data.records, "first": trainer.plan["probes"][0]["remat"]}


def saved_fit(args, trainer, state, restored_step):
    """Compare live weights (and local EMA) against a control and reopen the saved cursor on the mesh."""
    tree = (state.variables, state.ema) if args.local_dir else state.variables
    dump_params(args.out.with_suffix(".npz"), tree)
    _, position = restored_state(trainer)
    return {"step": int(as_numpy(state.step)), "restored_step": restored_step, "dataset_state": position}


def restored_state(trainer):
    """The step and this process's data position the trainer would resume
    from, restored the way `fit` restores: onto the mesh, which is the one
    way a local checkpoint can be read on a pool."""
    assert trainer.checkpoints is not None
    if trainer.checkpoints.latest is None:
        return None, None
    state, _, position = trainer.place()
    return int(jax.device_get(state.step)), None if position is None else position.decode()


def mode_token_budget(args) -> dict:
    tracker = LossRecorder()
    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=4, checkpoints=None, tracker=tracker)
    data = token_data(args, packed=False, loading=Loading(workers=0, threads=1, read_buffer=1))
    state = trainer.fit(data, tokens=80, log_every=1)
    return {"step": int(state.step), "updates": int(state.updates), "logged": len(tracker.losses)}


def mode_schedule_fit(args) -> dict:
    """`--steps` of `token_trainer` on a schedule of `--tokens` read in two orders, the first stage for
    60 committed tokens (`dew.data.phases` on `Tokens`): the step the run reached, the record its first stage
    ended at in the saved position, and the parameters beside the report."""
    from dew import _position
    from dew.data import presets
    from dew.data.sources.tokens import TokenFiles

    def ordered(seed: int):
        windows = TokenFiles(args.tokens).shuffle(seed).repeat()
        return windows.pipe(presets.token_windows, seq_len=args.seq_len, batch=None)

    trainer = token_trainer(args.name, args.out.parent, fsdp=1, seq_len=args.seq_len)
    state = trainer.fit(phases(Phase(ordered(0), Tokens(60)), Phase(ordered(1))).batch(BATCH),
                        steps=args.steps)
    dump_params(args.out.with_suffix(".npz"), state.variables)
    _, saved = restored_state(trainer)
    completed = [] if saved is None else _position.read(saved.encode()).completed
    return {"step": int(as_numpy(state.step)), "stage_ends": [end for _, end in completed]}


def mode_steps(args) -> dict:
    """Take steps from a checkpoint and capture every rank's losses. Fit logs only on rank zero."""
    trainer = build_trainer(args.name, args.run_dir, args.fsdp_size)
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    restored = checkpoints.latest
    state, _, _ = trainer.place()
    losses = []
    if args.steps:
        # A restore alone (no steps) reads no batch and compiles no step.
        rows = BATCH // args.processes
        images = global_images()[args.process_id * rows:(args.process_id + 1) * rows]
        batch = shard_batch(trainer.device_mesh, {"image": images})
        compiled = trainer.compile(state, batch)
        for _ in range(args.steps):
            state, loss, _, _, _, _ = compiled(state, batch)
            losses.append(float(as_numpy(loss)))
    if args.save and args.steps:
        checkpoints.save(int(as_numpy(state.step)), state, None)
        checkpoints.wait()
    dump_params(args.out.with_suffix(".npz"), state.variables)
    return {
        "losses": losses,
        "step": int(as_numpy(state.step)),
        "restored_step": restored,
        "checkpoint_path": checkpoints.directory,
        "sharding": sharding_facts(state.variables),
        "mesh_shape": {axis: int(size) for axis, size in trainer.device_mesh.shape.items()},
    }


def failing_local_directory(checkpoints, directory: Path | None, step: int):
    """An observation (`Observe`'s call, which every process makes alike) that, at step `step - 1`,
    waits for every save in flight (`Checkpoints.wait`) and puts a file where `directory` was, a
    process's local checkpoint directory (None on the processes whose saves go on), so that process's
    local save at `step` fails in orbax's background thread as a full or read-only disk would make it
    fail, and none before it."""
    def observed(state):
        if int(state.step) == step - 1:
            checkpoints.wait()
            if directory is not None and directory.is_dir():
                directory.rename(directory.with_name(directory.name + ".moved"))
                directory.write_text("not a directory")
    return observed


def mode_fit(args) -> dict:
    from room_support import local_commits, nospace

    from dew.checkpoints import PlaneCodec

    trainer = build_trainer(args.name, args.run_dir, args.fsdp_size,
                            local_dir=args.local_dir, local_every=args.local_every,
                            codec=PlaneCodec(min_bytes=1024) if args.plane_codec else None)
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    # Where the checkpoint on disk left this run, read before fit trains past it.
    restored_step, restored = restored_state(trainer)
    restored_from = None if restored_step is None else checkpoints.source(restored_step)
    rows = BATCH // args.processes
    if args.replicated:
        open_train = replicated_loader(args.records, args.workers)
    elif args.online:
        open_train = online_loader(args.records, args.workers, args.online, shared=args.shared)
    elif args.elastic:
        open_train = elastic_loader(args.records, args.workers)
    elif args.mounts:
        open_train = mounted_loader(args.workers, args.mounts, args.process_id)
    else:
        loader = indexed_loader(args.records, rows)
        if args.block_after:
            loader = BlockUntilKilled(loader, args.block_after)
        def open_train(partition):
            return iter(loader)
    trained: list[int] = []
    if args.exit_in_evaluation:
        # A validation split whose read past the run's last batch ends the process at once, as a kill does,
        # no cleanup run: inside the run's final evaluation, its only read but the one its start declares by.
        reading = open_train

        def open_train(partition):
            for index, batch in enumerate(reading(partition), start=1):
                trained.append(index)
                yield batch

    def open_validation(partition):
        if len(trained) >= args.steps:
            os._exit(9)
        yield next(iter(indexed_loader(args.records, rows)))

    from diffusion_support import RowsRead

    from dew.training import Observe
    # The variables, split over the processes by fsdp, which an observation gathers whole on each.
    observe = None if args.observe_every is None else Observe(args.observe_every,
                                                              lambda state: state.variables)
    if args.fail_local_save is not None:
        # The last process's local directory fails.
        failing = (Path(args.local_dir) / f"process{args.process_id}"
                   if args.process_id == args.processes - 1 else None)
        observe = Observe(1, failing_local_directory(checkpoints, failing, args.fail_local_save))
    if args.block_after:
        # The source's last batch trains the step `block_after` past where the run restored.
        observe = Observe(1, blocked(checkpoints, loader, (restored_step or 0) + args.block_after,
                                     Path(args.notify)))
    meets: dict[int, Callable[[], None]] = {}
    if args.full_local is not None and args.process_id == args.processes - 1:
        def full():
            raise nospace(args.full_local)
        meets[args.full_local] = full
    if args.killed_local is not None:
        meets[args.killed_local] = lambda: os._exit(9)
    try:
        with local_commits(checkpoints.local_path, meets) if meets else contextlib.nullcontext():
            state = trainer.fit(Loader(open_train, val=open_validation if args.exit_in_evaluation else None,
                                       batch=BATCH, records=args.records),
                                steps=args.steps, log_every=1, checkpoint_every=args.save_every,
                                observe=observe, metrics=(RowsRead(),) if args.exit_in_evaluation else ())
    except ValueError as refusal:
        if not args.refusal:
            raise
        # A refusal the run expects: what it refused with, and the steps it observed and saved first.
        return {"refused": type(refusal).__name__, "written_steps": checkpoints.committed(),
                "observed": [] if observe is None else [step for step, _ in observe.values]}
    if observe is not None:
        # Each observation is already whole on this host: written as it is, gathered by nothing.
        np.savez(args.out.with_suffix(".observed.npz"), **{
            f"{step}{jax.tree_util.keystr(path)}": np.asarray(leaf) for step, variables in observe.values
            for path, leaf in jax.tree_util.tree_flatten_with_path(variables)[0]})
    return {
        **saved_fit(args, trainer, state, restored_step),
        # A leaf whose shards are this process's and another's, not one replicated over both.
        "split_between_processes": any(not leaf.is_fully_addressable and not leaf.is_fully_replicated
                                       for leaf in jax.tree.leaves(state.variables)),
        "restored_dataset_state": restored,
        "restored_from": restored_from,
        "checkpoint_path": checkpoints.directory,
        "written_steps": sorted(int(step) for step in checkpoints._open().all_steps()),
        "local_path": None if args.local_dir is None else checkpoints.local_path,
        "local_steps": None if args.local_dir is None else sorted(
            int(step) for step in checkpoints._open_local().all_steps()),
    }


def retried_control(config, name: str, state, progress: dict) -> dict:
    """The control a local write alone at step 4 reads, its persistent save at 4 scored first: a save of its
    own, the persistent one's late scores none of its (row 16520)."""
    with config.checkpoints(name) as writer:
        writer.save(4, state, control=progress)
        writer.scored(4, {"val/loss": 0.25}, control={"patience": 9})
        writer.save_local(4, state, None, control=progress)
    with config.checkpoints(name) as reader:
        return reader.control(4)


def lone_restore_failures(checkpoints: Checkpoints, template, *, holder: int) -> None:
    """Each part of a restore a rank does on its own, failed on one of two: its template unfit, its scan of
    its local steps, `holder`'s own shards of the local one, and the persistent step's metadata. Both raise,
    the failing rank its own error and the other where that part is agreed, before what they do together. An
    interrupt past that ends both once they have read the step together (row 21033)."""
    from unittest import mock

    import orbax.checkpoint as ocp
    import pytest

    from dew import _coordination
    from dew._coordination import PeerCancelled, PeerFailure

    rank = jax.process_index()

    def refused(reader: Checkpoints, asked, step: int | None, failing: int, own: type[Exception], phase: str,
                unreadable: tuple[object, str] | None = None) -> None:
        broken = (mock.patch.object(*unreadable, side_effect=own("the disk is gone"))
                  if unreadable is not None and rank == failing else contextlib.nullcontext())
        with broken, pytest.raises(own if rank == failing else PeerFailure) as failed:
            reader.restore(asked, step)
        if isinstance(failed.value, PeerFailure):
            assert (failed.value.rank, failed.value.phase) == (failing, phase)

    unfit = dataclasses.replace(template, step=jax.ShapeDtypeStruct(
        (2,), template.step.dtype, sharding=template.step.sharding))
    refused(checkpoints, unfit if rank == 1 else template, 1, 1, ValueError, "checkpoint restore")
    # A scan of its local steps lists them as Orbax names committed steps, opening no manager there.
    refused(checkpoints, template, None, holder, OSError, "this process's local steps",
            (ocp.step, "standard_name_format"))
    manager = ocp.CheckpointManager
    refused(checkpoints, template, 1, holder, OSError, "checkpoint restore", (manager, "restore"))
    with Checkpoints(checkpoints.directory) as persistent:
        refused(persistent, template, 1, 1, OSError, "checkpoint restore", (manager, "metadata"))
        # An interrupt landing as rank one agrees is handed on once it has read the step with the other,
        # which hears it there.
        interrupted = (an_interrupt_at(0, _coordination.agree_process_phase) if rank == 1
                       else contextlib.nullcontext())
        with interrupted, pytest.raises(KeyboardInterrupt if rank == 1 else PeerCancelled):
            persistent.restore(template, 1)


def mode_local_made(args, *, lost: bool = False) -> dict:
    """Reopen a scored save on both tiers. A lost local copy reads rank zero's replica."""
    import json

    import pytest

    from dew._coordination import PeerFailure
    from dew.checkpoints._published import generation
    from dew.config import TrainerConfig

    config = TrainerConfig(checkpoint_dir=args.run_dir, name=args.name,
                           local_directory=args.local_dir, local_every=1)
    checkpoints = config.checkpoints(args.name)
    trainer = build_trainer(args.name, args.run_dir, args.fsdp_size)
    placed, _, _ = trainer.place()
    state = dataclasses.replace(placed, step=placed.step + 1)
    progress = {"consumed_examples": BATCH}
    with checkpoints:
        # One save on both tiers, as a fit pairs them (`dew.training._written`).
        paired = generation()
        checkpoints.save(1, state, control=progress, _save=paired)
        checkpoints.save_local(1, state, None, control=progress, _save=paired)
        checkpoints.scored(1, {"val/loss": 0.5}, control={"patience": 3})
    if lost:
        if jax.process_index() == 1:
            shutil.rmtree(Path(checkpoints.local_path))
        multihost_utils.sync_global_devices("local copy lost")
    with Checkpoints(checkpoints.directory) as persistent:
        expected = persistent.control(1)
    assert expected == {**progress, "patience": 3}
    checkpoints = config.checkpoints(args.name)
    made = jax.device_put(jnp.arange(3.0), jax.local_devices()[0])
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding),
                          state)
    template = dataclasses.replace(shapes, variables={**shapes.variables, "made": {"leaf": made}})
    with checkpoints:
        lone_restore_failures(checkpoints, template, holder=0 if lost else 1)
        restored, _ = checkpoints.restore(template, 1)
        report = {"control": checkpoints.control(1), "window": checkpoints.window_size(1)}
    newer = dataclasses.replace(state, step=state.step + 1)

    def write(value):
        with config.checkpoints(args.name) as writer:
            writer.save_local(2, dataclasses.replace(newer, microstep=newer.microstep + value), None,
                              control={"committed_tokens": value})
        if lost:
            # Earlier local writers recorded no save identifier.
            path = Path(writer.local_path) / "2" / "_CHECKPOINT_METADATA"
            metadata = json.loads(path.read_text())
            metadata["custom_metadata"].pop("save")
            path.write_text(json.dumps(metadata))
            if jax.process_index() == 1:
                shutil.rmtree(Path(writer.local_path))
        multihost_utils.sync_global_devices("local step replaced")

    write(0)
    with config._reading(args.name) as prepared:
        assert prepared.selected.step == 2
    if not lost:
        # Only rank one finished the next save before interruption. Rank zero still covers step 2.
        local = Path(checkpoints.local_path)
        backup = local.with_name("previous")
        if jax.process_index() == 0:
            local.rename(backup)
        with config.checkpoints(args.name) as writer:
            writer.save_local(3, dataclasses.replace(state, step=state.step + 2), None)
        if jax.process_index() == 0:
            shutil.rmtree(local)
            backup.rename(local)
        multihost_utils.sync_global_devices("partial advance")
    with config._reading(args.name, prepared) as unchanged:
        assert unchanged.checkpoints.control(2)["committed_tokens"] == 0
        assert unchanged.checkpoints.latest == 2
    write(1)
    if not lost:
        # The save the build prepared stands set aside beside the newer write of its step, which the reopen
        # reads, as prepared, until a later save's room deletes it.
        with config._reading(args.name, prepared) as reopened:
            assert reopened.checkpoints.control(2)["committed_tokens"] == 0
        with config.checkpoints(args.name) as writer:
            writer.save_local(3, dataclasses.replace(state, step=state.step + 2), None)
    # Saves an earlier Dew named no id of are pinned by their commit time, which the newer misses.
    failure = PeerFailure if lost and jax.process_index() == 1 else ValueError
    with pytest.raises(failure) as refused, config._reading(args.name, prepared):
        pytest.fail("reopened a replaced local checkpoint")
    if isinstance(refused.value, PeerFailure):
        assert refused.value.rank == 0 and refused.value.phase == "resume metadata"

    report["retried"] = retried_control(config, args.name, dataclasses.replace(state, step=state.step + 3),
                                        progress)

    def own(tree) -> list[np.ndarray]:
        return [np.asarray(shard.data) for leaf in jax.tree.leaves(tree) for shard in leaf.addressable_shards]

    written = own((state.variables, state.opt_state, state.ema))
    kept = {name: tree for name, tree in restored.variables.items() if name != "made"}
    read = own((kept, restored.opt_state, restored.ema))
    return {"refused": None, **report,
            "made": np.asarray(restored.variables["made"]["leaf"]).tolist(),
            "as_written": len(written) == len(read) and all(
                np.array_equal(left, right) for left, right in zip(written, read, strict=True))}


def mode_legacy_clocks(args) -> dict:
    """A pool's local step an earlier Dew wrote, its message clock's tables a row a knot of eighteen, some no
    count of passes reaches (`test_cross_pass._every_knot`), each split over the pool along its rows as that
    Dew's layout placed them, restored onto the run's own template: whether every process reads back its
    shards of the run's own state."""
    from test_cross_pass import CLOCKED, _every_knot, decoder

    from dew.nn.pass_rules import TimeReads
    from dew.objectives.lm import LMObjective

    spec = dataclasses.replace(CLOCKED, read_at=TimeReads(18))
    trainer = Trainer(LMObjective(decoder("attention", steps=9, messages=spec), seq_len=12), optax.sgd(0.1),
                      key=jax.random.key(0), mesh=MeshSpec(fsdp=args.fsdp_size),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1)),
                      checkpoints=Checkpoints(str(checkpoint_dir(args.run_dir, args.name)),
                                              local_directory=args.local_dir, local_every=1))
    placed, _, _ = trainer.place()
    # The state the step it is saved as records (`Checkpoints.restore` holds the two alike).
    state = dataclasses.replace(placed, step=placed.step + 1)
    earlier = jax.jit(functools.partial(_every_knot, held=spec.clock_rows, knots=18, renamed=True))(state)

    def split(leaf):
        if leaf.shape[:1] != (18,):
            return leaf
        rows = jax.sharding.NamedSharding(leaf.sharding.mesh, jax.sharding.PartitionSpec("fsdp"),
                                          memory_kind=leaf.sharding.memory_kind)
        return jax.jit(lambda each: each, out_shardings=rows)(leaf)

    # Written whole before it is read: a closed writer waits for its pending local write.
    with trainer.checkpoints as checkpoints:
        checkpoints.save_local(1, jax.tree.map(split, earlier), None)
    with trainer.checkpoints as checkpoints:
        restored, _ = checkpoints.restore(jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), state), 1)

    def own(tree) -> list[np.ndarray]:
        return [np.asarray(shard.data) for leaf in jax.tree.leaves(tree) for shard in leaf.addressable_shards]

    fields = ("variables", "opt_state", "ema")
    written, read = (own([getattr(tree, field) for field in fields]) for tree in (state, restored))
    return {"as_written": len(written) == len(read) and all(
        np.array_equal(left, right) for left, right in zip(written, read, strict=True))}


def cooled_refusal(fail: bool) -> dict:
    """`mode_pool_refusals`' cooldown case: a branch at step 1 opens the run's stream again for its own step,
    where this share, if it `fail`s, opens once and then fails (row 19842)."""
    from affine_run import FEATURES, Regression

    from dew.data import Memory
    from dew.data.compile import compile
    from dew.data.pipeline import Pipeline
    from dew.training import Cooldowns

    x = np.repeat(np.arange(64, dtype=np.float32)[:, None], FEATURES, axis=1)
    records = Memory({"x": x, "y": 2 * x[:, :2]})
    compiled = compile(Pipeline(records).shuffle(0).repeat().batch(BATCH),
                       validation=Pipeline(records).batch(BATCH), seed=0, loading=Loading(workers=0))
    opens = [0]

    def opened(partition):
        opens[0] += 1
        if fail and opens[0] > 1:
            raise ValueError("this process's share cannot open again")
        return compiled.train(partition)

    trainer = Trainer(Regression(), optax.inject_hyperparams(optax.sgd)(learning_rate=1e-2),
                      key=jax.random.key(0), mesh=MeshSpec())
    try:
        trainer.fit(dataclasses.replace(compiled, train=opened), steps=3, log_every=1, eval_every=100,
                    cooldowns=Cooldowns(at=(1,), length=1))
        return {"refused": None}
    except (ValueError, RuntimeError) as error:
        return {"refused": refusal(error)}


def mode_pool_refusals(args) -> dict:
    """Report inconsistent data shards on every process before training starts."""
    from affine_run import FEATURES, Regression

    from dew import _coordination
    from dew.data import Memory
    from dew.data.compile import compile
    from dew.data.pipeline import Pipeline

    rank = jax.process_index()

    def corpus(count: int, shift: int, identity: str | None = None) -> Memory:
        x = np.repeat(np.arange(shift, count + shift, dtype=np.float32)[:, None], FEATURES, axis=1)
        return Memory({"x": x, "y": 2 * x[:, :2]}, identity=identity)

    def batches(fail, fields, ends):
        if fail:
            raise ValueError("this process's share holds no rows")
        while ends is None or ends > 0:
            x = np.ones((BATCH // jax.process_count(), FEATURES), np.float32)
            yield {name: value for name, value in {"x": x, "y": 2 * x[:, :2]}.items() if name in fields}
            if ends is not None:
                ends -= 1

    def stream(count: int, shift: int, identity: str | None = None) -> Loader:
        return compile(Pipeline(corpus(count, shift, identity)).shuffle(0).repeat().batch(BATCH), seed=0,
                       loading=Loading(workers=0))

    def reads(fail: bool = False, fields: tuple[str, ...] = ("x", "y"), ends: int | None = None) -> Loader:
        return Loader(lambda partition: batches(fail, fields, ends), None, batch=BATCH, records=None)

    def unopened(fail: bool) -> Loader:
        def opened(partition):
            if fail:
                raise ValueError("this process's share cannot open")
            return batches(fail=False, fields=("x", "y"), ends=None)
        return Loader(opened, None, batch=BATCH, records=None)

    class Named(Regression):
        named_inputs = "x"

    def inferred() -> dict:
        # An objective declaring its input off the run's first batch (`Objective.named_inputs`) over a second
        # share that holds none: its process borrows the first share's first batch, the first keeps the stream
        # it primed, and both choose their streams in one round (row 19780), refused where the empty one ends.
        trainer = Trainer(Named(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec())
        uneven = Loader(lambda share: batches(fail=False, fields=("x", "y"), ends=0 if share.index else None),
                        None, batch=BATCH, records=None)
        try:
            trainer.fit(uneven, steps=2, log_every=1)
            return {"refused": None}
        except (ValueError, RuntimeError) as error:
            return {"refused": refusal(error)}

    def handed(fail: bool, steps: int) -> dict:
        # A state one step into an update of two, handed to a checkpointed run at its cap already (3), which
        # rolls it back and saves its stream's start, opened only for that save, or one that reads on (4),
        # opening its stream as it starts (row 19780).
        inside = Trainer(Regression(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec(),
                         accumulation=2).fit(stream(64, 0), steps=3, log_every=1)
        trainer = Trainer(Regression(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec(),
                          accumulation=2, checkpoints=Checkpoints(f"{args.run_dir}/handed-{steps}"))
        try:
            ended = trainer.fit(unopened(fail), steps=steps, log_every=1, state=inside, checkpoint_final=True)
            return {"refused": None, "step": int(ended.step)}
        except (ValueError, RuntimeError) as error:
            return {"refused": refusal(error), "step": None}

    def trained(data, checkpoints=None, **flags) -> dict:
        from recording import RecordingTracker

        heard = RecordingTracker()
        trainer = Trainer(Regression(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec(),
                          checkpoints=checkpoints, tracker=heard)
        try:
            trainer.fit(data, steps=2, log_every=1, **flags)
            refused = None
        except (ValueError, RuntimeError) as error:
            refused = refusal(error)
        steps = [step for step, scalars in heard.scalars if "train/loss" in scalars]
        return {"refused": refused, "steps": steps}

    other = rank == 1
    outcomes = {
        "same": trained(stream(64, 0)),
        "content": trained(stream(64, int(other))),
        "named": trained(stream(64, int(other), "shared")),
        "count": trained(stream(64 + 32 * other, 0)),
        "first_read": trained(reads(fail=other)),
        "eof": trained(reads(ends=1 if other else None)),
        "ended": trained(reads(ends=1)),
        "layout": trained(reads(fields=("x",) if other else ("x", "y"))),
        "saved": trained(stream(64, 0), Checkpoints(str(Path(args.run_dir) / "saved")), checkpoint_every=1),
        "handed": handed(fail=other, steps=3),
        "handed_on": handed(fail=other, steps=4),
        "inferred": inferred(),
        "cooled": cooled_refusal(fail=other),
    }
    outcomes["latest"] = Checkpoints(str(Path(args.run_dir) / "saved")).latest
    _coordination.agreed("the saved run's listing", lambda: True)
    resumed_from = Path(args.run_dir) / "saved"
    if other:
        # A listing taken before step 2 was committed: a copy of the directory without it.
        resumed_from = Path(args.run_dir) / "saved-before-2"
        shutil.copytree(Path(args.run_dir) / "saved", resumed_from, ignore=lambda _, names: [
            name for name in names if name == "2"])
    resumed = Trainer(Regression(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec(),
                      checkpoints=Checkpoints(str(resumed_from)))
    try:
        outcomes["stale"] = {"refused": None, "restored": int(resumed.place()[0].step)}
    except (ValueError, RuntimeError) as error:
        outcomes["stale"] = {"refused": refusal(error), "restored": None}
    _coordination.agreed("the pool after its refusals", lambda: True)
    return outcomes


def mode_fp8_sites(args) -> dict:
    """How the pool ends `measured_fp8_sites` on CPUs, which have no FP8
    tensor cores, and when process 1's tree lacks a site the others hold:
    each outcome is the error's type and text, and every process then
    passes one more agreement, which a rank left behind would block."""
    from dew import _coordination
    from dew.quantization import measured_fp8_sites

    full = {"params": {"wide": {"kernel": np.zeros((64, 96), np.float32)},
                       "narrow": {"kernel": np.zeros((32, 32), np.float32)}}}
    lacking = {"params": {"wide": full["params"]["wide"]}}

    def outcome(variables) -> str:
        try:
            measured_fp8_sites(variables, ("wide", "narrow"), 8)
        except (ValueError, _coordination.PeerFailure) as error:
            return f"{type(error).__name__}: {error}"
        return "measured"

    unsupported = outcome(full)
    missing = outcome(lacking if jax.process_index() == 1 else full)
    after = _coordination.agreed("after the refusals", lambda: True)
    return {"unsupported": unsupported, "missing": missing, "after": after}


def _profiled_fit(args, profile_dir: Path, phase: str, observe=None) -> dict:
    """A run of `args.steps` steps under a profile window writing to `profile_dir`, observed by `observe`
    where given, and the pool's barrier after it: its failure, the step it reached, this rank's capture
    manifests and the ranks the barrier met."""
    from dew._coordination import agree_process_phase
    from dew.training import ProfileWindow

    loader = indexed_loader(args.records, BATCH // args.processes)
    trainer = Trainer(make_objective(), optax.adam(1e-3), key=jax.random.key(0),
                      advanced=TrainerAdvanced(profile=ProfileWindow(str(profile_dir), steps=2, warmup=0)))
    error, step = None, None
    try:
        step = int(trainer.fit(Loader(lambda partition: iter(loader), None, batch=BATCH, records=None),
                               steps=args.steps, log_every=1,
                               **({} if observe is None else {"observe": observe})).step)
    except BaseException as failure:
        error = failure
    manifests = len(list((profile_dir / f"process-{args.process_id}").glob("capture-*/manifest.json")))
    recovered = agree_process_phase(None, phase=phase)
    return {"failed": None if error is None else
            f"{type(error).__name__}: {error} | {'; '.join(getattr(error, '__notes__', ()))}",
            "step": step, "manifests": manifests, "recovered": recovered}


def mode_profile_failures(args) -> dict:
    """A profile window failing on a rank, two ways, one fit after the other on one pool (a profile never ends
    a run). `start`: its directory a file, which rank 0 makes before either starts, so no rank's capture
    starts and every rank trains on with no window. `stop`: rank 0's capture directory replaced by a file
    while the window traces (by an observer, which runs at each step on the loop), so its trace cannot be
    written as the window stops, a directory under a file being one no user can make, root included, while
    rank 1's stop starts its export; the run's cleanup waits for that export
    (`dew.telemetry.profile.exported`), so its manifest is written as the fit returns."""
    import shutil

    from dew.training import Observe

    start, stop = Path(args.profile_dir) / "start", Path(args.profile_dir) / "stop"
    if args.process_id == 0:
        start.parent.mkdir(parents=True, exist_ok=True)
        start.write_text("occupied")  # a file where the capture must mkdir

    def locked(state) -> int:
        # On rank 0, the window's capture a file in its directory's place, at the window's first step,
        # before it stops.
        if jax.process_index() == 0:
            for capture in (stop / "process-0").glob("capture-*"):
                if capture.is_dir():
                    shutil.rmtree(capture)
                    capture.write_bytes(b"")
        return 0

    return {"start": _profiled_fit(args, start, "after profiling failure"),
            "stop": _profiled_fit(args, stop, "after the profile stop failure", Observe(1, locked))}


FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROMPTS = ["a red bird", "two cats on a mat", "a harbour at dawn", "rain on the roof",
           "bread and jam", "birds at dawn", "a short note", "the sun set"]


class GlobalMean:
    """A metric that reads a whole batch field with numpy.

    The trainer gathers every field before metrics run on process zero, so
    the scalar covers the complete coordinated global batch.
    """
    name = "global_mean"

    def __init__(self):
        from dew.artifacts import ImageGrid

        self.reads = ImageGrid

    def __call__(self, artifact, batch) -> tuple[float, int]:
        values = np.asarray(batch["image"], np.float64)
        return float(values.sum()), values.size

    def merge(self, accumulated, contribution):
        return accumulated[0] + contribution[0], accumulated[1] + contribution[1]

    def finalize(self, accumulated):
        return accumulated[0] / accumulated[1]


def text_to_image(args):
    """A tiny text-to-image diffusion objective over the committed CLIP
    fixture, and this process's share of a batch of its images and prompts."""
    from dew.diffusion import presets
    from dew.inputs import Condition, Field, InputSpec
    from dew.interop.encoders import CLIPText
    from dew.nn.backbones.dit import SimpleDiT
    from dew.objectives.diffusion import DiffusionObjective

    encoder = CLIPText.from_pretrained(str(FIXTURES / "clip" / "tiny"))
    rows = BATCH // args.processes
    mine = slice(args.process_id * rows, (args.process_id + 1) * rows)
    # As a run's data holds it (`DiffusionObjective.data`): the prompts' tokens, and the prompts as text.
    batch = {"image": global_images()[mine],
             "text": {name: value[mine] for name, value in encoder.tokenize(PROMPTS).items()},
             "captions": np.asarray(PROMPTS)[mine]}
    objective = DiffusionObjective(
        SimpleDiT(patch_size=4, emb_features=32, num_layers=1, num_heads=2, mlp_ratio=1),
        presets.Flow(),
        InputSpec(Field("image", (RES, RES, 3)), {"textcontext": Condition(encoder)}),
        guidance=None, steps=2)
    return objective, batch


def mode_validate(args) -> dict:
    """A real diffusion validation pass in the pool, scored by the clip metric.

    The artifact and the batch the metric reads are shards of global arrays on
    every process here, which numpy cannot read at all, so this is the topology
    a validation that gathers nothing dies in. CLIP and its tokenizer come from
    the committed tiny fixture, so nothing downloads.
    """
    from dew.eval import CLIPDistance

    tiny = str(FIXTURES / "clip" / "tiny")
    objective, batch = text_to_image(args)
    scored = ScoreRecorder()
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=args.fsdp_size), advanced=SHARDED,
                      checkpoints=None, tracker=scored)
    data = Loader(train=lambda partition: iter([batch] * args.steps), val=lambda partition: iter([batch]),
                   records=BATCH * args.steps, batch=BATCH)
    state = trainer.fit(data, steps=args.steps, log_every=1, eval_every=args.steps,
                        metrics=(CLIPDistance(modelname=tiny), GlobalMean()), preview=True)
    return {
        "process_index": jax.process_index(),
        "process_count": jax.process_count(),
        "step": int(as_numpy(state.step)),
        "scores": scored.scores,
        "drawn": scored.drawn,
        "failed": scored.failed,
    }


def mode_tracked(args) -> dict:
    """A JEPA run in the pool with a tracker attached.

    The tracker draws on process zero, so its artifact has to arrive already
    complete: a renderer that reached for a shard of a global array would take
    this run down, and one that gathered from the one drawing process would
    wedge the pool in a collective the others never enter.
    """
    from dew.training.tracker import render

    drawn: list = []

    class Drawing(LossRecorder):
        def artifact(self, value, step):
            if isinstance(value, RECORD_TYPES):
                return
            payload = render(value)
            drawn.append({
                "type": type(value).__name__,
                "rendered": payload is not NotImplemented,
                "features": [int(size) for size in np.shape(value.features)],
                "std": float(np.std(np.asarray(value.features, np.float32))),
            })

    objective = jepa_objective()
    rows = BATCH // args.processes
    mine = slice(args.process_id * rows, (args.process_id + 1) * rows)
    batch = {"image": global_images()[mine],
             "label": np.arange(BATCH, dtype=np.int32)[mine]}
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=args.fsdp_size), advanced=SHARDED,
                      checkpoints=None, tracker=Drawing())
    data = Loader(train=lambda partition: iter([batch] * args.steps), val=lambda partition: iter([batch]),
                   records=BATCH * args.steps, batch=BATCH)
    state = trainer.fit(data, steps=args.steps, log_every=1, eval_every=args.steps, preview=True)
    return {"process_index": jax.process_index(), "drawn": drawn,
            "step": int(as_numpy(state.step))}


SEQ_LEN = 15
VOCAB = 64


def token_batch() -> np.ndarray:
    """The global token batch the pipeline runs train on: BATCH rows of
    SEQ_LEN + 1 ids."""
    return np.random.default_rng(0).integers(0, VOCAB, size=(BATCH, SEQ_LEN + 1)).astype(np.int32)


def pipeline_trainer(stage: int, microbatches, fsdp: int):
    """A four-layer decoder on the stage axis, the same model and seed on
    every topology."""
    from dew.objectives.lm import LMObjective
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=32, num_layers=4,
                         num_heads=4, num_kv_heads=2, mlp_features=64, max_seq_len=SEQ_LEN)
    return Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0),
                   mesh=MeshSpec(fsdp=fsdp, stage=stage), microbatches=microbatches,
                   advanced=SHARDED, checkpoints=None, tracker=None)


def pipeline_losses(trainer, rows, steps: int):
    """`steps` steps of the compiled step over this process's `rows` of the
    token batch, with the losses and the final state on its stored layers
    (`Trainer.stored`), as a step holds its runs stacked."""
    state, _, _ = trainer.place()
    batch = shard_batch(trainer.device_mesh, {"text": rows})
    compiled = trainer.compile(state, batch)
    losses = []
    for _ in range(steps):
        state, loss, _, _, _, _ = compiled(state, batch)
        losses.append(float(loss))
    return losses, trainer.stored(state)


class Uncounted(RuntimeError):
    """Rank 1's FLOP count failing, as its thread reads its program (`counts_failing_on_rank_one`)."""


@contextlib.contextmanager
def counts_failing_on_rank_one() -> Iterator[None]:
    """Within the block, each FLOP count of rank 1 (on its own thread, `dew-step-flops`) fails as it reads its
    program (`Uncounted`), every other read of a program as it is."""
    executable = jax.stages.Compiled.runtime_executable

    def read(self: jax.stages.Compiled):
        if jax.process_index() == 1 and threading.current_thread().name == "dew-step-flops":
            raise Uncounted
        return executable(self)

    jax.stages.Compiled.runtime_executable = read
    try:
        yield
    finally:
        jax.stages.Compiled.runtime_executable = executable


def mode_fit_uncounted(args) -> dict:
    """A two-process fit keeping no rung record whose plan's FLOP count fails on rank 1 alone, which logs
    none of its counts: the run's end raises the count's failure there (`StepCompiler._counting`,
    `steps_kept`) and its peer hears it at the cleanup's agreement; each rank's next fit, its count whole,
    trains (row 20788: a count tracked only where its plan was kept or logged ran past rank 1's run
    unseen)."""
    from affine_run import FEATURES, Regression

    from dew._coordination import PeerFailure

    def batches(partition):
        x = np.ones((BATCH // jax.process_count(), FEATURES), np.float32)
        while True:
            yield {"x": x, "y": 2 * x[:, :2]}

    trainer = Trainer(Regression(), optax.sgd(1e-2), key=jax.random.key(0), mesh=MeshSpec())
    outcomes = []
    for counting in (counts_failing_on_rank_one, contextlib.nullcontext):
        try:
            with counting():
                trainer.fit(Loader(batches, None, batch=BATCH, records=None), steps=1, log_every=1)
            outcomes.append(None)
        except (Uncounted, PeerFailure) as failed:
            outcomes.append(type(failed).__name__)
    return {"outcomes": outcomes}


def mode_compile_agreed(args) -> dict:
    """A public compile on every rank whose plan's FLOP count fails on rank 1 alone: that rank raises its
    count's failure and its peer hears it at the compile's agreement (`agreed`), neither returning a step
    its peer will not run (row 20789's review)."""
    from dew._coordination import PeerFailure

    rows = BATCH // args.processes
    mine = token_batch()[args.process_id * rows:(args.process_id + 1) * rows]
    trainer = pipeline_trainer(1, None, args.fsdp_size)
    state, _, _ = trainer.place()
    try:
        with counts_failing_on_rank_one():
            trainer.compile(state, shard_batch(trainer.device_mesh, {"text": mine}))
    except (Uncounted, PeerFailure) as failed:
        return {"refused": type(failed).__name__}
    return {"refused": None}


def mode_pipeline(args) -> dict:
    """`--steps` steps of a two-stage pipeline in the pool: each process
    holds its rows of the batch and half of every stage's devices."""
    rows = BATCH // args.processes
    mine = token_batch()[args.process_id * rows:(args.process_id + 1) * rows]
    # The step's split where the command names one, else the planner's.
    trainer = pipeline_trainer(args.stage_size, args.microbatches, args.fsdp_size)
    losses, state = pipeline_losses(trainer, mine, args.steps)
    dump_params(args.out.with_suffix(".npz"), state.variables)
    return {
        "process_index": jax.process_index(),
        "losses": losses,
        "sharding": sharding_facts(state.variables),
        "mesh_shape": {axis: int(size) for axis, size in trainer.device_mesh.shape.items()},
    }


def mode_evaluation_clocks(args) -> dict:
    """With different local clocks all ranks must draw evaluation noise and report on root's clock."""
    objective, batch = text_to_image(args)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                      advanced=SHARDED, checkpoints=None, tracker=None)
    state, _, _ = trainer.place()
    data = Loader(train=lambda partition: iter([batch]), val=lambda partition: iter([batch]),
                  records=BATCH, batch=BATCH)
    ahead = 4 * jax.process_index()
    result = Evaluation.run(trainer.objective, state.variables, data.val, key=state.key, loss=True,
                            step=5 + ahead, schedule_step=np.int32(3 + ahead), mesh=trainer.device_mesh)
    return {"step": result.step, "event": list(result.event_key), "scores": result.scalars}


def mode_training_contract(args) -> dict:
    """A rejected shard, and the checkpoint its dropped window leaves, in a real pool."""
    from test_training_transactions import SHORT_SCALE, Tiny

    class Rows(Tiny):
        def loss(self, variables, batch, step):
            return super().loss(variables, {**batch, "bad": jnp.any(batch["bad"])}, step)

    checkpoints = Checkpoints(args.run_dir)
    def build():
        return Trainer(Rows(composite=True), optax.adamw(.03, weight_decay=.1), key=jax.random.PRNGKey(9),
                       accumulation=2, advanced=TrainerAdvanced(dynamic_scale=SHORT_SCALE),
                       checkpoints=checkpoints)
    trainer = build()
    state, _, _ = trainer.place()
    rank, processes = jax.process_index(), jax.process_count()
    per_process = 8 // processes
    begin, end = rank * per_process, (rank + 1) * per_process
    data = []
    for attempt in range(4):
        weights = np.array([1., .5, 1., .5, 0., 0., 0., 0.], np.float32)
        bad = np.zeros(8, bool)
        bad[-1] = attempt == 1
        local = {"y": np.linspace(1., 2., 8, dtype=np.float32)[begin:end],
                 "mask": weights[begin:end], "bad": bad[begin:end], "active": np.array(1, np.int32)}
        data.append(shard_batch(trainer.device_mesh, local))
    step = trainer.compile(state, data[0])
    flags = []
    for attempt, batch in enumerate(data):
        state, loss, _, finite, accepted, _ = step(state, batch)
        flags.append([bool(as_numpy(finite)), bool(as_numpy(accepted))])
        if attempt == 1:
            checkpoints.save(2, state, None, {"loss": float(as_numpy(loss))})
    checkpoints.wait()
    uninterrupted = as_numpy(state)
    resumed_trainer = build()
    restored, _, _ = resumed_trainer.place()
    step = resumed_trainer.compile(restored, data[2])
    for batch in data[2:]:
        restored, *_ = step(restored, batch)
    resumed = as_numpy(restored)
    same = all(np.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(uninterrupted), jax.tree.leaves(resumed), strict=True))
    return {"flags": flags, "resumed_equal": same,
            "state": [np.asarray(x).tolist() for x in jax.tree.leaves(resumed)],
            "clocks": [int(resumed.step), int(resumed.microstep), int(resumed.updates)],
            "scale": float(resumed.scale.scale)}


def mode_replicated_rollout(args) -> dict:
    """One synchronous sampled rollout where both processes read the one data share (`tensor`
    across them), its reward stochastic and different on each process. The share's first reader
    scores and packs; the other enters the draw, scores nothing and trains on the first reader's
    rows."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.rl import GRPOObjective, RolloutScheduler
    from dew.sampling import Sampling

    rank, processes = jax.process_index(), jax.process_count()
    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=12,
                              dtype="float32")
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    drawn = np.random.default_rng(rank)
    scored = []

    def reward(text, record):
        scored.append(text)
        return float(drawn.random())

    objective = GRPOObjective(model, seq_len=7, variables=params)
    rollout = RolloutScheduler.sampled(objective, reward, groups=2, max_new_tokens=4,
                                       sampling=Sampling(temperature=0.8, top_k=5, pad_token_id=12))
    trainer = Trainer(objective, optax.sgd(0.01), key=jax.random.key(5), mesh=MeshSpec(tensor=processes),
                      advanced=dataclasses.replace(SHARDED, rollout=rollout))
    state, _, _ = trainer.place()
    partition = DataPartition.of(trainer.device_mesh)
    packed = rollout(state, rollout_prompts(), jax.random.key(9), objective=objective)
    handed = {name: np.asarray(multihost_utils.process_allgather(np.asarray(packed[name])))
              for name in ("input_ids", "response_mask", "advantages", "old_log_probs")}
    rewarded = multihost_utils.process_allgather(np.asarray(len(scored), np.int64))
    return {"partition": {"count": partition.count, "readers": partition.readers},
            "rewarded": np.asarray(rewarded).tolist(),
            "handed": {name: value.tolist() for name, value in handed.items()}}


def _rejected_inputs(model, state, local, rollout, sampling, inputs_for, rank, objective) -> dict:
    """Each rank-local invalid input the pool must refuse on every rank (a
    token past the vocabulary, a zero prompt length, a split key, a
    component only one rank can describe), and the refusal it raised; both
    ranks return from each before the next."""
    from dew.sampling import generate

    invalid_errors = {}
    # A component only one rank can describe: its closure holds an object
    # whose identity is this process's address.
    captured = None if rank == 0 else object()

    def rewrite(state, logits):
        return jax.lax.select(captured is None, logits, logits)

    for fault in ("token", "length", "key", "component"):
        broken = {name: np.array(value, copy=True) for name, value in local.items()}
        if rank == 1:
            if fault == "token":
                broken["prompt"][0, -1] = 13
            elif fault == "length":
                broken["prompt_length"][0] = 0
        key = jax.random.split(jax.random.key(23), 2) if fault == "key" and rank == 1 else jax.random.key(23)
        try:
            if fault == "component":
                generate(model, state.variables, inputs_for(local), 4, key=key,
                         sampling=dataclasses.replace(sampling, logits=(jax.tree_util.Partial(rewrite),)))
            else:
                rollout(state, broken, key, objective=objective)
        except (ValueError, RuntimeError) as error:
            # The refusal's category, which the test reads, not its wording.
            invalid_errors[fault] = type(error).__name__
        else:
            raise AssertionError("rank-local invalid input was accepted")
        reached = multihost_utils.process_allgather(np.asarray(rank, np.int32))
        if reached.tolist() != [0, 1]:
            raise AssertionError("a rank did not return from input rejection")
    return invalid_errors


def _meshless_rollout(state, local, rollout, rank, objective) -> dict:
    """A rollout over weights on no mesh, which samples each process's own
    prompts: process 1's zero prompt length is its own refusal, and process
    0 samples its rows without waiting on it."""
    broken = {name: np.array(value, copy=True) for name, value in local.items()}
    if rank == 1:
        broken["prompt_length"][0] = 0
    outcome = {}
    try:
        outcome["rows"] = len(rollout(state, broken, jax.random.key(29), objective=objective)["input_ids"])
    except (ValueError, RuntimeError) as error:
        outcome["refused"] = type(error).__name__
    reached = multihost_utils.process_allgather(np.asarray(rank, np.int32))
    if reached.tolist() != [0, 1]:
        raise AssertionError("a rank did not return from its own rollout")
    return outcome


def mode_rollout(args) -> dict:
    """One sampled rollout and one GRPO update across the pool.

    Each process generates its own rows over parameters sharded across both
    processes' devices. One padded shape and a fixed decode trip count keep
    collectives aligned despite different row lengths and EOS outcomes.
    Both ranks also reject an invalid input from one peer. A rendezvous after
    sampling proves both ranks returned before the update runs.
    """
    from dew.batch import VALID_ROWS
    from dew.objectives.rl import GRPOObjective, RolloutScheduler
    from dew.sampling import Sampling, generate

    rank, processes = jax.process_index(), jax.process_count()
    model, params, batch, local = pooled_rollout()
    rows = len(local["prompt"])
    # Select a real first token as EOS; other rows reach it at different steps.
    from rl_support import prompt_inputs

    greedy = generate(model, params, prompt_inputs(batch), 4, key=jax.random.key(1),
                      sampling=Sampling(temperature=0))
    eos = int(np.asarray(greedy.tokens)[0, 4])
    sampling = Sampling(temperature=0, eos_token_ids=eos, pad_token_id=12)
    objective = GRPOObjective(model, seq_len=7, variables=params)
    records = []
    rollout = RolloutScheduler.sampled(objective, lambda text, record: float(len(text)),
                                       groups=2, max_new_tokens=4, sampling=sampling, log=records.append)
    trainer = Trainer(objective, optax.sgd(0.01), key=jax.random.key(5),
                      mesh=MeshSpec(fsdp=args.fsdp_size),
                      advanced=dataclasses.replace(SHARDED, rollout=rollout))
    state, _, _ = trainer.place()
    facts = sharding_facts(state.variables)
    began = time.monotonic()
    rolled = rollout(state, local, jax.random.key(9), objective=objective)
    sampled_seconds = time.monotonic() - began
    # Bounded rendezvous: a rank stranded in a collective never reaches it.
    arrivals = multihost_utils.process_allgather(np.asarray(rank, np.int64))
    # Stochastic draws over the placed parameters: keys fold in the global
    # row index, so the pool draws what one process draws for the same rows.
    drawn = generate(model, state.variables, prompt_inputs(local), 4, key=jax.random.key(21),
                     sampling=Sampling(temperature=0.8, top_k=5, eos_token_ids=eos, pad_token_id=12)).host()
    # A resident global array reaches the task as it is: a process cannot
    # fetch the rows the other process's devices hold, so a host round trip
    # would fail here before any model ran.
    from dew.inference import TextGeneration

    resident = shard_batch(trainer.device_mesh, {"prompt": local["prompt"]})["prompt"]
    controls = Sampling(temperature=0.8, top_k=5, eos_token_ids=eos, pad_token_id=12)
    through_task = TextGeneration(model, state.variables)(
        resident, 4, key=jax.random.key(27), sampling=controls
    ).host()
    direct = generate(
        model, state.variables, local["prompt"], 4, key=jax.random.key(27), sampling=controls
    ).host()
    invalid_errors, meshless = {}, {}
    if processes > 1:
        invalid_errors = _rejected_inputs(model, state, local, rollout, sampling, prompt_inputs, rank,
                                          objective)
        meshless = _meshless_rollout(trainer.initial_state(), local, rollout, rank, objective)
    single = None
    if processes == 1:
        single = rolled
    # Leave one partly filled share and one entirely filled out with repeats. Both enter the same
    # generation program. Only real prompts supply groups to the update.
    valid = rank * rows + np.arange(rows) < len(batch["prompt"]) // 2 - 1
    tail = {**local, VALID_ROWS: valid}
    data = Loader(train=lambda partition: iter([tail]), val=None, records=rows * processes,
                   batch=rows * processes)
    final = trainer.fit(data, steps=1, log_every=1, checkpoint_every=None)
    assert records[-1].groups == int(valid.sum())
    dump_params(args.out.with_suffix(".npz"), final.variables["params"])
    return {
        "process_count": processes,
        "arrivals": arrivals.tolist(),
        "sampled_seconds": sampled_seconds,
        "sharding": facts,
        "eos": eos,
        "prompt_lengths": local["prompt_length"].tolist(),
        "invalid_errors": invalid_errors,
        "meshless": meshless,
        "input_ids": np.asarray(rolled["input_ids"]).tolist(),
        "response_mask": np.asarray(rolled["response_mask"]).tolist(),
        "old_log_probs": np.asarray(rolled["old_log_probs"]).tolist(),
        "behavior_log_probs": np.asarray(rolled["behavior_log_probs"]).tolist(),
        "session_index": np.asarray(rolled["session_index"]).tolist(),
        "step": int(final.step),
        "drawn_tokens": np.asarray(drawn.tokens).tolist(),
        "drawn_lengths": np.asarray(drawn.lengths).tolist(),
        "drawn_behavior": np.asarray(drawn.behavior_log_probs).tolist(),
        "drawn_raw": np.asarray(drawn.raw_log_probs).tolist(),
        "resident_addressable": bool(resident.is_fully_addressable),
        "resident_tokens": np.asarray(through_task.tokens).tolist(),
        "resident_behavior": np.asarray(through_task.behavior_log_probs).tolist(),
        "direct_tokens": np.asarray(direct.tokens).tolist(),
        "direct_behavior": np.asarray(direct.behavior_log_probs).tolist(),
        "single": None if single is None else {
            name: np.asarray(value).tolist() for name, value in single.items()},
    }


def mode_inference_pipeline(args) -> dict:
    """Load diffusion and LM runs on the mesh with process-local prompts and results, and serve the first."""
    from reference_error import assert_rows_near

    import dew
    from dew.inference import ImageRequest, ScoringServer, TextToImage
    from dew.sampling import Sampling

    rank = jax.process_index()
    mesh, layout = MeshSpec(fsdp=args.fsdp_size), Layout(min_shard=TINY)
    images = dew.pipeline(args.run_dir, mesh=mesh, layout=layout)
    prompts = ["a", "b", "c", "d", "e", "f"]
    text = dew.pipeline(args.lm_dir, mesh=mesh, layout=layout)
    requests = ["the ", "a ", "some ", "one ", "two ", "four "]
    if args.processes > 1:
        rows = len(prompts) // args.processes
        prompts = prompts[rank * rows:(rank + 1) * rows]
        requests = requests[rank * rows:(rank + 1) * rows]
    drawn = images(prompts, steps=3, key=5)
    assert isinstance(drawn, Images) and drawn.images is not None
    generated = text(requests, key=5, sampling=Sampling(temperature=0, eos_token_ids=255))
    default_images = dew.pipeline(args.run_dir)(prompts, steps=3, key=5).host().images
    np.testing.assert_allclose(default_images, drawn.host().images, atol=2e-5, rtol=2e-5)

    def served(count: int) -> list[Images]:
        """`count` requests alike, answered in one pass of a server of the image task."""
        assert isinstance(images, TextToImage)
        server = ScoringServer(*images.scoring(steps=3))
        asked = [server.submit(ImageRequest(prompts, key=5)) for _ in range(count)]
        server.run()
        return [each.result() for each in asked]

    assert_rows_near(served(1)[0].host().images, drawn.host().images, "served", scaled=2e-5)
    rejected = []
    if args.processes > 1:
        from jax.experimental import multihost_utils

        prepared = images.prepare(prompts, steps=3, key=5)
        padded_one = images.prepare(prompts[:1], steps=3, key=5)
        # All ranks compile the slice of the global noise array. Only one supplies it.
        short = dataclasses.replace(prepared, noise=prepared.noise[:, :-1])
        calls = {
            "prompts": lambda: images.prepare([] if rank == 1 else prompts, steps=3, key=5),
            "guidance": lambda: images(prompts, steps=3, key=5, guidance="invalid" if rank == 1 else 3.0),
            "steps": lambda: images(prompts, steps=0 if rank == 1 else 3, key=5),
            "row_count": lambda: images.prepare(prompts[:1] if rank == 1 else prompts, steps=3, key=5),
            "prepared": lambda: images(short if rank == 1 else prepared, steps=3, key=5),
            "prepared_rows": lambda: images(dataclasses.replace(padded_one, rows=rank + 1), steps=3, key=5),
            "request_kind": lambda: images(prepared if rank == 1 else prompts, steps=3, key=5),
            "budget": lambda: dataclasses.replace(text, max_new_tokens=None if rank == 1 else 4)(requests,
                                                                                                 key=5),
            # Alike requests, one on one rank and two on the other: a walk, and one mapped over two.
            "served": lambda: served(rank + 1),
        }
        for name, call in calls.items():
            try:
                call()
            except (ValueError, RuntimeError, AssertionError):
                rejected.append(name)
            else:
                raise AssertionError(f"{name}: a bad request on the peer was accepted")
            arrivals = multihost_utils.process_allgather(np.asarray(rank, np.int32))
            assert arrivals.tolist() == [0, 1]
    return {
        "process_count": jax.process_count(),
        "rejected": rejected,
        "image_axes": placement_axes(drawn.images.sharding),
        "mesh_axes": list(mesh.build().axis_names),
        "image_rows": drawn.rows,
        "images": drawn.host().images.tolist(),
        "token_axes": placement_axes(generated.tokens.sharding),
        "rows": generated.rows,
        "tokens": generated.host().tokens.tolist(),
        "text": list(generated.text),
        "parameter_axes": split_by(jax.tree.leaves(text.variables)),
    }


def continuation_prompts() -> tuple[np.ndarray, np.ndarray]:
    """Six left-padded prompts of different real lengths.

    Rows 0-2 belong to process zero and rows 3-5 to process one. Three rows
    per process do not fill the two local devices of a four-device mesh, so
    each process also places a padded prompt row, and the continuations of
    that padded prompt must not reach anybody's result.
    """
    prompts = np.array([[3, 4, 5, 6], [0, 9, 10, 5], [1, 2, 3, 4],
                        [0, 0, 7, 8], [7, 8, 9, 1], [0, 0, 0, 2]], np.int32)
    return prompts, np.array([4, 3, 4, 2, 4, 1], np.int32)


def mode_continuations(args) -> dict:
    """Several continuations per prompt over a pool, with padded prompt rows.

    Each process hands in its own prompts and asks for the same count. The
    result stays row-sharded and prompt major, and a process reads back its
    own prompts' continuations. A rank asking for a different count has to be
    refused on both ranks, before either issues a decode collective.
    """
    from dew.inference import TextGeneration
    from dew.inference.loading import place
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.inputs import ModelInputs
    from dew.sampling import Sampling

    rank, processes = jax.process_index(), jax.process_count()
    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=12,
                              dtype="float32")
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    placed = place(params, MeshSpec(fsdp=args.fsdp_size), Layout(min_shard=TINY))
    prompts, lengths = continuation_prompts()
    rows = len(prompts) // processes
    local = slice(rank * rows, (rank + 1) * rows)

    def prompt_inputs(tokens, real):
        mask = np.arange(tokens.shape[1])[None, :] >= tokens.shape[1] - real[:, None]
        return ModelInputs(jnp.asarray(tokens), {"attention_mask": jnp.asarray(mask)})

    task = TextGeneration(model, placed, sampling=Sampling(temperature=0.9, top_k=5,
                                                           eos_token_ids=11, pad_token_id=12), n=3)
    request = prompt_inputs(prompts[local], lengths[local])
    result = task(request, 4, key=7)
    host = result.host()
    rejected = []
    if processes > 1:
        try:
            task(request, 4, key=7, n=2 if rank == 1 else 3)
        except (ValueError, RuntimeError, AssertionError) as failure:
            rejected.append(str(failure)[:160])
        else:
            raise AssertionError("a peer's different continuation count was accepted")
        # A rank stranded in a collective never reaches this rendezvous.
        arrivals = multihost_utils.process_allgather(np.asarray(rank, np.int32))
        if arrivals.tolist() != list(range(processes)):
            raise AssertionError("a rank did not return from the rejected request")
    from dew.interop import Pretrained
    source = Pretrained.load(Path(__file__).parent / "fixtures/hf/diffusion-gemma-workflow",
                             dtype="float32", max_seq_len=32)
    canvas_prompts = ["<bos> t5 t7 t9 t11", "<bos> t6 t8 t10 t12"] * 2
    canvas_rows = len(canvas_prompts) // processes
    canvas_prompts = canvas_prompts[rank * canvas_rows:(rank + 1) * canvas_rows]
    # Weights on no mesh serve each process's own request: ranks asking for
    # different row counts are not a pool and agree on nothing. (`place`
    # below moves the source's own leaves onto the mesh, so this runs first.)
    canvas_alone = source.block_generation()(canvas_prompts[:rank + 1], 7, key=11).rows
    canvas = source.block_generation().bind(place(source.variables, MeshSpec(fsdp=args.fsdp_size),
                                                  Layout(min_shard=TINY)))
    canvases = canvas(canvas_prompts, 7, n=2, key=11)
    canvas_host = canvases.host()
    canvas_rejected = False
    if processes > 1:
        try:
            canvas(canvas_prompts, 7, n=3 if rank == 1 else 2, key=11)
        except (ValueError, RuntimeError, AssertionError):
            canvas_rejected = True
        else:
            raise AssertionError("a peer's different canvas count was accepted")
        arrivals = multihost_utils.process_allgather(np.asarray(rank, np.int32))
        assert arrivals.tolist() == list(range(processes))
    # Row keys from a root each rank holds apart (row 13493): its real rows' key words, folded on the mesh.
    from dew.nn.inputs import RowPlan, mesh_of

    plan = RowPlan.over(mesh_of(placed), rows)
    row_keys = plan.host(jax.random.key_data(plan.keys(jax.random.key(100 + rank))))
    return {
        "process_count": processes,
        "axes": placement_axes(result.tokens.sharding),
        "mesh_axes": list(MeshSpec(fsdp=args.fsdp_size).build().axis_names),
        "global_rows": int(result.tokens.shape[0]),
        "rows": result.rows,
        "rejected": rejected,
        "row_keys": np.asarray(row_keys).tolist(), "rows_each": rows,
        "tokens": np.asarray(host.tokens).tolist(),
        "lengths": np.asarray(host.lengths).tolist(),
        "terminated": np.asarray(host.terminated).tolist(),
        "behavior": np.asarray(host.behavior_log_probs).tolist(),
        "raw": np.asarray(host.raw_log_probs).tolist(),
        "canvas_rejected": canvas_rejected,
        "canvas_rows": canvases.rows,
        "canvas_alone": canvas_alone,
        "canvas_tokens": np.asarray(canvas_host.tokens).tolist(),
        "canvas_lengths": np.asarray(canvas_host.lengths).tolist(),
        "canvas_steps": np.asarray(canvas_host.decoder_steps).tolist(),
    }


MIXED_NEW = 3


def mixed_token_lengths() -> np.ndarray:
    """Real token counts of the token batch: rows 0-4 whole, rows 5-7 shorter.

    Under the trainer's halving process zero pads nothing and process one
    does, which is the split that makes validity a rank-local property.
    """
    width = SEQ_LEN + 1
    return np.array([width] * 5 + [width - 1, width - 2, width - 3], np.int32)


def mixed_validity_inputs(prompts: np.ndarray, lengths: np.ndarray, *, explicit: bool):
    """What a host producer hands generation for these left-padded rows.

    A producer that padded nothing omits validity, the way `PolicyCollector`
    does (`pad_token_rows`). `explicit` spells the field out
    on every row instead, which is the reference a pool has to reproduce.
    """
    from dew.nn.inputs import ModelInputs

    mask = np.arange(prompts.shape[1])[None, :] >= prompts.shape[1] - lengths[:, None]
    if not explicit and mask.all():
        return ModelInputs(jnp.asarray(prompts))
    return ModelInputs(jnp.asarray(prompts), {"attention_mask": jnp.asarray(mask)})


def mixed_validity_batch(rows: slice, *, explicit: bool) -> dict:
    """A training batch whose validity is omitted where nothing was padded."""
    from dew.nn.inputs import ModelInputs

    tokens = token_batch()[rows]
    mask = np.arange(tokens.shape[1])[None, :] < mixed_token_lengths()[rows][:, None]
    if not explicit and mask.all():
        return {"text": ModelInputs(jnp.asarray(tokens))}
    return {"text": ModelInputs(jnp.asarray(tokens), {"attention_mask": jnp.asarray(mask)})}


MIXED_RATE = 0.1
"""The learning rate of the mixed-validity step. Plain unclipped SGD, so the
update is the rate times the gradient and comparing updates compares gradient
magnitudes; Adam's first step would normalize them away."""


def mixed_validity_trainer(fsdp: int):
    """The pipeline model under plain SGD, for the mixed-validity regression."""
    from dew.objectives.lm import LMObjective
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=VOCAB, emb_features=32, num_layers=4,
                         num_heads=4, num_kv_heads=2, mlp_features=64, max_seq_len=SEQ_LEN)
    return Trainer(LMObjective(model, SEQ_LEN), optax.sgd(MIXED_RATE), key=jax.random.key(0),
                   mesh=MeshSpec(fsdp=fsdp), advanced=SHARDED,
                   checkpoints=None, tracker=None)


def mixed_validity_step(trainer, batch: dict, out: Path | None = None) -> dict:
    """One step over `batch`, with the update each parameter took.

    The update is the gradient scaled by the rate, so a caller can compare
    gradients between topologies instead of the state an optimizer with
    memory would have reached.
    """
    state, _, _ = trainer.place()
    placed = shard_batch(trainer.device_mesh, batch)
    compiled = trainer.compile(state, placed)
    before = params_dict(state.variables)  # the step consumes `state`
    updated, loss, _, _, _, _ = compiled(state, placed)
    after = params_dict(updated.variables)
    update = {name: after[name] - before[name] for name in after}
    if out is not None:
        np.savez(out.with_suffix(".npz"), **after)
        np.savez(out.with_suffix(".update.npz"), **update)
    return {"placed_fields": sorted(placed["text"].token_fields),
            "loss": float(as_numpy(loss)), "batch_sharding": sharding_facts(placed),
            "update": update}


def mode_mixed_validity(args) -> dict:
    """Generation and one training step where only some processes padded.

    Process zero's rows fill their width, so its producer omits validity;
    process one's are padded and carry it. Generation has to agree one schema
    before it digests the request, and placement has to materialize the field
    before it assembles the batch, or the two processes hand the same step two
    different pytrees.
    """
    from dew.layout import token_validity
    from dew.nn.inputs import agreed_validity
    from dew.sampling import Sampling, generate

    rank, processes = jax.process_index(), jax.process_count()
    prompts = rollout_prompts()
    rows = BATCH // processes
    mine = slice(rank * rows, (rank + 1) * rows)
    local = mixed_validity_inputs(prompts["prompt"][mine], prompts["prompt_length"][mine],
                                  explicit=args.explicit)
    trainer = mixed_validity_trainer(args.fsdp_size)
    state, _, _ = trainer.place()
    agreed = agreed_validity(local, processes, phase="mixed validity request")
    drawn = generate(trainer.objective.model, state.variables, local, MIXED_NEW, key=3,
                     sampling=Sampling(temperature=0)).host()
    trained = mixed_validity_step(
        trainer, mixed_validity_batch(mine, explicit=args.explicit), args.out)
    return {
        "process_index": rank,
        "local_fields": sorted(local.token_fields),
        "agreed_fields": sorted(agreed.token_fields),
        "agreed_all_true": (None if not agreed.token_fields else
                            bool(np.all(np.asarray(token_validity(agreed.token_fields))))),
        "placed_fields": trained["placed_fields"],
        "tokens": np.asarray(drawn.tokens).tolist(),
        "raw_log_probs": np.asarray(drawn.raw_log_probs, np.float64).tolist(),
        "loss": trained["loss"],
        "update_scale": max(float(np.max(np.abs(leaf))) for leaf in trained["update"].values()),
        "batch_sharding": trained["batch_sharding"],
    }


def mode_decoding_components(args) -> dict:
    """Decoding components over a pool, and the disagreements it has to refuse.

    Every process resolves its own chain and criteria. A pool that agreed only
    on their shapes would run two different policies and never say so, so the
    disagreements here keep the shapes identical and change the values: one
    rank bans a different token, and one rank names a different function.
    """
    from dew.inference import TextGeneration
    from dew.inference.loading import place
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.inputs import ModelInputs
    from dew.sampling import Sampling, decoding

    rank, processes = jax.process_index(), jax.process_count()
    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=12,
                              dtype="float32",
                              num_nextn_predict_layers=1)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    placed = place(params, MeshSpec(fsdp=args.fsdp_size), Layout(min_shard=TINY))
    prompts, lengths = continuation_prompts()
    rows = len(prompts) // processes
    local = slice(rank * rows, (rank + 1) * rows)
    mask = np.arange(prompts.shape[1])[None, :] >= prompts.shape[1] - lengths[:, None]
    request = ModelInputs(jnp.asarray(prompts[local]), {"attention_mask": jnp.asarray(mask[local])})

    def raise_last(state, scores):
        return scores.at[:, -1].add(4.0)

    chain = (decoding.RepetitionPenalty(1.3), jax.tree_util.Partial(raise_last),
             decoding.Temperature(0.8), decoding.TopK(5))
    task = TextGeneration(model, placed,
                          sampling=Sampling(temperature=0.8, top_k=5, pad_token_id=12, logits=chain,
                                            stopping=(decoding.MaxNewTokens(3),)))
    result = task(request, 4, key=7).host()
    # An explicit chain replaces these sampling filters. Their rank-local
    # values are not part of the executed policy or its agreement identity.
    equivalent = task(request, 4, key=7,
                      sampling=Sampling(temperature=0.3 + rank, top_k=2 + rank, pad_token_id=12,
                                        logits=chain)).host()
    for name in ("tokens", "lengths", "terminated", "behavior_log_probs", "raw_log_probs"):
        if not np.array_equal(getattr(result, name), getattr(equivalent, name)):
            raise AssertionError(f"unused sampling filters changed {name}")

    independent = {str(asking): _meshless_request(model, prompts, mask, asking)
                   for asking in ((0, 1) if processes == 1 else (rank,))}
    refused, undefined = [], None
    if processes > 1:
        from decoding_divergences import refused_divergences

        refused = refused_divergences(task, request, chain, raise_last)
        undefined = _undefined_draw(task, request, rank, processes)
        agreed = task(request, 4, key=7,
                      sampling=dataclasses.replace(task.sampling, logits=chain,
                                                   stopping=(decoding.EndOfSequence(jnp.asarray([5],
                                                                                                jnp.int32)),
                                                             ))).host()
        if int(agreed.lengths.sum()) < 1:
            raise AssertionError("the agreed request emitted nothing")
    searched, drafted = _ragged_decoding_checks(model, params, prompts, placed, request)
    return {
        "process_index": rank,
        "rows": int(result.rows),
        "tokens": result.tokens.tolist(),
        "lengths": result.lengths.tolist(),
        "behavior": np.round(result.behavior_log_probs, 5).tolist(),
        "refused": refused,
        "undefined": undefined,
        "independent": independent,
        "beam_tokens": searched.tokens.tolist(),
        "beam_lengths": searched.lengths.tolist(),
        "draft_tokens": drafted.tokens.tolist(),
        "draft_lengths": drafted.lengths.tolist(),
    }


def _meshless_request(model, prompts, mask, asking: int) -> dict:
    """What weights on no mesh answer a process that asks for 1 + 2 * `asking`
    rows and 3 + `asking` tokens: its own request, whatever another asks.
    The weights are initialized afresh, since `place` puts the leaves of the
    tree it is given on its mesh."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling import Sampling, generate

    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    rows = 1 + 2 * asking
    own = ModelInputs(jnp.asarray(prompts[:rows]), {"attention_mask": jnp.asarray(mask[:rows])})
    answer = generate(model, params, own, 3 + asking, key=jax.random.key(11),
                      sampling=Sampling(temperature=0.8, top_k=5, pad_token_id=12)).host()
    return {"tokens": np.asarray(answer.tokens).tolist(), "lengths": np.asarray(answer.lengths).tolist()}


def _undefined_draw(task, request, rank: int, processes: int) -> str:
    """One chain on every rank, which leaves no distribution on the last
    process's rows only: the check reads every row, so every rank refuses,
    and all return before the next request."""
    def undefined_where_the_last_process_reads(state, scores):
        rows = jnp.arange(scores.shape[0])[:, None]
        return jnp.where(rows >= scores.shape[0] * (processes - 1) // processes, -jnp.inf, scores)

    try:
        task(request, 4, key=7,
             sampling=dataclasses.replace(task.sampling,
                                          logits=(jax.tree_util.Partial(undefined_where_the_last_process_reads),)))
    except ValueError as failure:
        undefined = str(failure)
    else:
        raise AssertionError("a row without a distribution was drawn from")
    arrivals = multihost_utils.process_allgather(np.asarray(rank, np.int32))
    if arrivals.tolist() != list(range(processes)):
        raise AssertionError("a rank did not return from the undefined draw")
    return undefined


def _ragged_decoding_checks(model, params, prompts, placed, request):
    """Check search and speculation while peers finish different-length rows."""
    from dew.inference import TextGeneration
    from dew.nn.kernels import generation
    from dew.nn.kv_cache import KVCache
    from dew.sampling import Beam, Sampling, Speculative, decoding

    # Ragged rows: a criterion ends some of them early, so the search and the
    # speculative block both have to finish while their peers keep going.
    # A token the greedy walk of the global prompts reaches at different
    # steps, so the rows end raggedly. It is read from the whole batch on
    # unsharded weights, so every process resolves the same component.
    walked = jnp.asarray(prompts)
    for _ in range(3):
        step = jnp.argmax(model.apply(params, walked)[:, -1], axis=-1)[:, None].astype(jnp.int32)
        walked = jnp.concatenate([walked, step], axis=1)
    early = (decoding.EndOfSequence(jnp.asarray([int(walked[0, -1])], jnp.int32)),)
    policy = Sampling(pad_token_id=12, stopping=early, strategy=Beam(width=3, length_penalty=0.7))
    searched = TextGeneration(model, placed, sampling=policy, n=2)(request, 4, key=7).host()
    if (processes := jax.process_count()) > 1:
        # Over a paged pool split among the processes' rows, sized for every process's prompts.
        paged = model.with_kv_cache(KVCache(page_size=2, groups=processes))
        with generation.chosen(paged_decode="gathered"):
            found = TextGeneration(paged, placed, sampling=policy, n=2)(request, 4, key=7).host()
        np.testing.assert_array_equal(found.tokens, searched.tokens)
    drafted = TextGeneration(model, placed,
                             sampling=Sampling(temperature=0, pad_token_id=12, stopping=early,
                                               strategy=Speculative(block=3)))(
                                 request, 5, key=7).host()
    plain = TextGeneration(model, placed,
                           sampling=Sampling(temperature=0, pad_token_id=12, stopping=early))(request, 5,
                                                                                              key=7).host()
    if not np.array_equal(drafted.tokens, plain.tokens):
        raise AssertionError("speculation and sampling disagreed on a greedy pool run")
    return searched, drafted


def mode_masked_generation(args) -> dict:
    """Native MDLM row keys and setup failures over the real CPU pool."""
    from dew.inference.loading import place
    from dew.interop import Pretrained
    from dew.nn.inputs import ModelInputs

    rank, processes = jax.process_index(), jax.process_count()
    source = Pretrained.load(Path(__file__).parent / "fixtures/hf/llada-tiny",
                             dtype="float32")
    prompts = np.asarray([[120, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                          [0, 0, 120, 5], [0, 6, 7, 8], [0, 0, 0, 9]], np.int32)
    valid = np.asarray([[1, 1, 1, 1]] * 3 + [[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]], bool)
    rows = len(prompts) // processes
    mine = slice(rank * rows, (rank + 1) * rows)
    # Weights on no mesh serve each process's own request: ranks asking with
    # different prompt widths are not a pool and agree on nothing. (`place`
    # below moves the source's own leaves onto the mesh, so this runs first.)
    alone = source.text_generation()(jnp.asarray(prompts[mine][:, -(3 + rank):]), 4, steps=2, key=7)
    task = source.text_generation().bind(place(source.variables, MeshSpec(fsdp=args.fsdp_size),
                                              Layout(min_shard=TINY)))
    fields = {} if valid[mine].all() else {"attention_mask": jnp.asarray(valid[mine])}
    request = ModelInputs(jnp.asarray(prompts[mine]), fields)
    result = task(request, 8, steps=5, key=7, n=2).host()
    np.testing.assert_array_equal(result.tokens[:, :4], np.repeat(prompts[mine], 2, axis=0))
    assert np.all(result.tokens[:, 4:] != 120)
    refused = []
    if processes > 1:
        for label in ("token_type_ids", "steps"):
            invalid = request
            steps = 5
            if rank == 1:
                if label == "token_type_ids":
                    extra = {"token_type_ids": jnp.zeros((rows, 4), jnp.int32)}
                    invalid = request.replace(token_fields={**request.token_fields, **extra})
                else:
                    steps = 0
            try:
                task(invalid, 8, steps=steps, key=7, n=2)
            except (ValueError, RuntimeError) as error:
                diagnostic = " ".join([str(error), *getattr(error, "__notes__", ())])
                assert label in diagnostic and "rank 1" in diagnostic, diagnostic
                refused.append(label)
            else:
                raise AssertionError(f"rank one's invalid {label} request was accepted")
            np.testing.assert_array_equal(multihost_utils.process_allgather(np.asarray(rank, np.int32)),
                                          np.arange(processes))
        recovered = task(request, 8, steps=5, key=7, n=2).host()
        np.testing.assert_array_equal(recovered.tokens, result.tokens)
    return {"rows": result.rows, "tokens": result.tokens.tolist(), "lengths": result.lengths.tolist(),
            "terminated": result.terminated.tolist(), "decoder_steps": result.decoder_steps.tolist(),
            "valid_lengths": valid[mine].sum(axis=1).tolist(), "refused": refused,
            "alone_width": int(alone.host().tokens.shape[1])}


def mode_host_training(args) -> dict:
    """One global clipped update on resident and companion-CPU state."""
    import functools

    from dew.distributed.host import companion_mesh
    from dew.objectives.base import Aux, Objective

    class Coupled(Objective):
        def fresh_variables(self, key, held):
            return {"params": {"small": jnp.ones(8), "large": jnp.ones(16)}}

        def loss(self, variables, batch, step):
            weights = variables["params"]
            x = batch["x"]
            return (jnp.sum(weights["small"]) * jnp.mean(x)
                    + jnp.sum(weights["large"]) * jnp.mean(x ** 2)), Aux({})

    reports = {}
    compute_devices, transaction_devices = [], []
    for process in range(jax.process_count()):
        devices = sorted((d for d in jax.devices() if d.process_index == process), key=lambda d: d.id)
        middle = len(devices) // 2
        compute_devices.extend(devices[:middle])
        transaction_devices.extend(devices[middle:])

    class SeparateLanes(Trainer):
        @functools.cached_property
        def device_mesh(self):
            return self.mesh.build(devices=compute_devices)

        @functools.cached_property
        def state_mesh(self):
            return (companion_mesh(self.device_mesh, transaction_devices)
                    if self.host_master else self.device_mesh)

    rows = np.arange(8, dtype=np.float32)
    local = np.array_split(rows, jax.process_count())[jax.process_index()]
    for name, host in (("resident", ()), ("host", ("variables",))):
        trainer = SeparateLanes(Coupled(), optax.chain(optax.clip_by_global_norm(.5), optax.sgd(.1)),
                          key=jax.random.key(0), mesh=MeshSpec(fsdp=2),
                          advanced=TrainerAdvanced(layout=Layout(host=host, min_shard=1, tolerance=1.)))
        state, _, _ = trainer.place()
        batch = shard_batch(trainer.device_mesh, {"x": local})
        state, loss, _, _, _, _ = trainer.compile(state, batch)(state, batch)
        reports[name] = {"params": jax.tree.map(lambda x: x.tolist(), as_numpy(state.variables)),
                         "loss": float(loss), "step": int(state.step)}
    reports["compute_devices"] = [d.id for d in compute_devices]
    reports["transaction_devices"] = [d.id for d in transaction_devices]
    return reports


def mode_streamed_refused(args) -> dict:
    """A fresh fit choosing its layout across two processes on stand-in H100s that hold both steps, its
    hosts' memory stated fast, process 1's streamed compile refused for memory as XLA refuses one
    (`compiled_if_it_fits` answering None there): each process's choice, whether it streams, and how many
    streamed steps it compiled to price. A bf16 step, which the part's datasheet prices: an unpriced device
    plan keeps the devices' layout before any streamed step compiles."""
    from test_host_training import assumed_on_cpu, streaming_data, streaming_decoder

    from dew.training import execution
    from dew.training.ahead import stand_in_gpus
    from dew.training.memory import host_memory_stated

    whole, priced = execution.HostExecution.compiled_whole, []

    def compiled(self, *given):
        priced.append(True)
        found = whole(self, *given)
        return (None, found[1]) if args.process_id == 1 else found
    execution.HostExecution.compiled_whole = compiled
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.local_devices(), 80 * 2 ** 30), host_memory_stated(1e20):
        trainer = streaming_decoder(dtype=jnp.bfloat16)
        trainer.fit(streaming_data(), steps=1, log_every=100)
    return {"streams": trainer.host_master, "choice": trainer.layout_choice.record(), "priced": len(priced)}


def mode_overfull_straddled(args) -> dict:
    """A fresh fit choosing its layout across two processes on stand-in H100s whose pools straddle its state
    between steps, process 0's two MiB, process 1's roomy: each process's refusal, where it refused, and the
    field sets its choice tried keeping in the host's memory, which the pool's one reading of the state's
    overflow decides (`Overfull`, agreed in `Layout.validate`)."""
    from model_support import memory_limited_to
    from test_host_training import assumed_on_cpu, one_planned, streaming_data

    from dew.training.ahead import stand_in_gpus

    memory = memory_limited_to(2 * 2 ** 20) if args.process_id == 0 else 80 * 2 ** 30
    refused = None
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.local_devices(), memory):
        trainer = one_planned()
        try:
            trainer.fit(streaming_data(), steps=1, log_every=100)
        except Exception as error:  # The outcome each process reports, compared across them.
            refused = type(error).__name__
    choice = trainer.layout_choice
    return {"refused": refused, "spilled": None if choice is None else choice.record()["spilled"]}


def mode_whole_validation(args) -> dict:
    """The validation passes of the evaluated objectives in `--part` i (`POOLED`'s ith), and in part 0
    `Perplexity`'s, on this pool, as `tests/test_whole_validation.py` runs them on one process."""
    from objective_data import corpus_windows
    from test_whole_validation import POOLED, evaluated, grown, perplexity

    from dew.training import evaluation

    index = int(args.part)
    root = Path(args.run_dir) / f"process{jax.process_index()}"
    windows = corpus_windows(root / "corpus")
    # Exclude the coordinated admission. Any later compile while scoring is a miss.
    with compiled_while(evaluation, "_score_split", apart="admitting") as compiled:
        passes = {name: evaluated(name, windows, root / name) for name in POOLED[index]}
        if not index:
            grown(windows)
    scored = sorted(set(compiled))
    if index:
        return {"passes": passes, "compiled_while_scoring": scored}
    return {"passes": passes, "perplexity": perplexity(windows), "one": perplexity(windows, 1),
            "compiled_while_scoring": scored}


def mode_host_depths(args, *, warm: bool = False) -> dict:
    """The scores `depth_reports` names on this pool, each process's pass over its own devices, its loss
    asked, warm or scored."""
    from test_whole_validation import depth_reports

    return {"scores": depth_reports(MeshSpec().build(jax.local_devices()), loss=True, warm=warm)}


def mode_host_depths_warm(args) -> dict:
    return mode_host_depths(args, warm=True)


def mode_host_fields(args) -> dict:
    """The names a validation pass's metric read on this pool, as `named_records` reads them on one
    process: each process reads its share of the split, and the names, which no device holds, meet
    the gathered batch on the host."""
    from test_whole_validation import named_records

    return {"seen": named_records(MeshSpec().build())}


@dataclasses.dataclass(frozen=True)
class Imaged:
    """A record's or packed window's tokens laid out as the image the
    reconstruction objective trains on, so what it learns depends on which
    records each step read."""
    def __call__(self, element) -> dict[str, np.ndarray]:
        tokens = np.asarray(element["text"], np.int64)
        return {"image": np.resize(tokens % 256, (RES, RES, 3)).astype(np.uint8)}


def matrix_data(read: str, cached: str, rejecting: bool, packed: bool, cache_dir: Path):
    """One cell of the data matrix compiled for training: the matrix prefix; a cache the pool fills
    (`cache`), or the prefix's published generation read in its place (`published`); online packing into
    eight-token windows (from the published plan where published); then a global shuffle where the order
    stays indexed and a windowed one where it streams."""
    from dew.data.cache import Cache
    from dew.data.compile import compile

    pipeline = matrix_prefix(rejecting, lengths=cached == "published")
    if cached == "cache":
        pipeline = pipeline.cache(Cache(str(cache_dir)))
    elif cached == "published":
        pipeline = pipeline.cache(published_matrix(rejecting, packed, cache_dir))
    if packed:
        pipeline = pipeline.pack(8, bins=2)
    pipeline = pipeline.map(Imaged(), identity="imaged@1")
    indexed = read == "memory" or (read == "indexed" and (cached == "published"
                                                          or not (cached == "cache" or rejecting or packed)))
    order = pipeline.shuffle(0, window=None if indexed else 8).repeat()
    return compile(order.batch(BATCH), read=read, seed=0,
                   loading=Loading(workers=0, threads=1, read_buffer=1))


def mode_decision_publish(args) -> dict:
    """The slot release at `--release`, placed over the pool's devices with its readout partitioned
    across the processes (`Layout(min_shard=1)`), published as both publishers read it: written by
    `SafetensorsReload` into `--run-dir`, and exported as `NCCLPush` sends it, a tensor at a time read
    home by the pool together (`reading_home`), into the `.npz` beside the report. Every process takes
    part; process 0 writes both, the others read along."""
    from dew.collective import reading_home
    from dew.inference import rollouts
    from dew.interop import Pretrained

    mesh = MeshSpec(fsdp=jax.device_count()).build()
    placed = Pretrained.load(args.release, dtype="float32", mesh=mesh,
                             layout=Layout(min_shard=1, tolerance=1.0))
    written = rollouts.SafetensorsReload(placed, Path(args.run_dir), (), "vllm", dtype="float32")
    written.write(placed.variables)
    with reading_home("push export", writes=jax.process_index() == 0):
        exported = rollouts._published(placed, placed.variables, jnp.dtype("float32")).export()
        tensors = {name: exported[name] for name in sorted(exported)}
    if jax.process_index() == 0:
        np.savez(args.out.with_suffix(".npz"), **tensors)
    leaves = jax.tree.leaves(placed.head_variables)
    return {"partitioned": any(not leaf.is_fully_addressable for leaf in leaves)}


def mode_matrix(args) -> dict:
    """Train one cell of the data matrix (`--cell read,cache,rejecting,packed`)
    for `--steps`, from where the run directory's checkpoint left it. `batches`
    is a digest of each batch this process read, in the order it read them;
    `restarted` what its resume found differing in its saved data plan, where
    its data started again (`DataRestarted`, which process 0 reports), else None."""
    from recording import RecordingTracker

    from dew.data.dataset import tapped
    from dew.telemetry.records import DataRestarted

    read, cached, rejecting, packed = args.cell.split(",")
    # A published cell reads the generation its test published once (`--prepared`), as every run of a
    # prepared dataset does; a cache the pool fills lives beside its run.
    cache_dir = Path(args.prepared) if cached == "published" else Path(args.run_dir).parent / "cache"
    data = matrix_data(read, cached, rejecting == "rejecting", packed == "packed", cache_dir)
    recorded = RecordingTracker()
    trainer = build_trainer(args.name, args.run_dir, args.fsdp_size, tracker=recorded)
    restored_step = trainer.checkpoints.latest
    batches = []
    train = tapped(data.train, lambda batch: batches.append(hashlib.sha256(b"".join(
        np.ascontiguousarray(batch[name]).tobytes() for name in sorted(batch))).hexdigest()))
    try:
        state = trainer.fit(Loader(train, None, batch=BATCH, records=MATRIX_RECORDS),
                            steps=args.steps, log_every=1,
                            checkpoint_every=args.save_every)
    except ValueError as refusal:
        if not args.refusal:
            raise
        # A refusal the cell expects, as its saved position is restored or later: what it refused with,
        # the checkpoints its directory holds, and the batches it read before.
        assert trainer.checkpoints is not None
        return {"refused": type(refusal).__name__, "written_steps": trainer.checkpoints.committed(),
                "batches": batches}
    return {**saved_fit(args, trainer, state, restored_step),
            "lowering": None if data.plan is None else data.plan.lowering,
            "batches": batches, "restarted": next((list(value.differs) for _, value in recorded.artifacts
                                                   if isinstance(value, DataRestarted)), None)}


def mode_watched_agreement(args) -> dict:
    """An agreement rank 1 reaches once rank 0, waiting at it, warned of it (every half second, as the pool's
    environment states), the warning handed on through the coordination service: what this process warned."""
    from dew import _coordination

    client, warned = _coordination._client(), []

    def kept(record) -> None:
        warned.append(record.getMessage())
        if len(warned) == 1:
            client.key_value_set("dew/test/warned", "1")

    _coordination._log.addFilter(kept)
    if args.process_id == 1:
        client.blocking_key_value_get("dew/test/warned", 60_000)
    _coordination.agree_process_phase(None, phase="a slow rank's agreement")
    return {"warned": warned}


def mode_unstated_ramp(args) -> dict:
    """A configured run saved under a batch ramp, then resumed with none, the second process's position saying
    nothing of the ramp: what each process raises, and whether the run's record was kept."""
    from test_data_resume_modes import SilentElsewhere, configured

    where = Path(args.run_dir)
    record, refused = where / "run" / "run.json", None
    configured(where, (8, 24, 8), 1, "relaxed", trainer=SilentElsewhere)
    written = record.read_bytes()
    try:
        configured(where, None, 2, "relaxed", trainer=SilentElsewhere)
    except Exception as error:
        refused = type(error).__name__
    return {"refused": refused, "record kept": record.read_bytes() == written}


MODES = {"matrix": mode_matrix, "token_budget": mode_token_budget, "schedule_fit": mode_schedule_fit,
         "decision_publish": mode_decision_publish, "watched_agreement": mode_watched_agreement,
         "host_training": mode_host_training, "streamed_refused": mode_streamed_refused,
         "overfull_straddled": mode_overfull_straddled,
         "whole_validation": mode_whole_validation, "host_fields": mode_host_fields,
         "host_depths": mode_host_depths, "host_depths_warm": mode_host_depths_warm,
         "topology": mode_topology, "data": mode_data, "online_data": mode_online_data,
         "packed": functools.partial(mode_data, packed=True), "masked_generation": mode_masked_generation,
         "packed_fit": mode_packed_fit, "reads": mode_reads, "placed_bank": mode_placed_bank,
         "inference_pipeline": mode_inference_pipeline,
         "continuations": mode_continuations,
         "decoding_components": mode_decoding_components,
         "rollout": mode_rollout, "mixed_validity": mode_mixed_validity,
         "replicated_rollout": mode_replicated_rollout,
         "steps": mode_steps, "fit": mode_fit, "validate": mode_validate,
         "tracked": mode_tracked, "pipeline": mode_pipeline, "compile_agreed": mode_compile_agreed,
         "fit_uncounted": mode_fit_uncounted,
         "training_contract": mode_training_contract, **EVALUATION_MODES,
         "evaluation_clocks": mode_evaluation_clocks,
         "profile_failures": mode_profile_failures, "pool_refusals": mode_pool_refusals,
         "local_made": mode_local_made, "local_made_lost": functools.partial(mode_local_made, lost=True),
         "legacy_clocks": mode_legacy_clocks,
         "fp8_sites": mode_fp8_sites, "unstated_ramp": mode_unstated_ramp}


def parse_args(argv=None):
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--stage-size", type=int, default=1)
    parser.add_argument("--microbatches", type=int)
    parser.add_argument("--name", default="worker")
    parser.add_argument("--run-dir")
    parser.add_argument("--lm-dir", help="an LM run directory for the pipeline mode")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--explicit", action="store_true",
                        help="spell validity out on every row instead of omitting it")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--observe-every", type=int, help="fit observes its parameters every so many steps")
    parser.add_argument("--local-dir", help="every process's local checkpoint directory")
    parser.add_argument("--local-every", type=int)
    parser.add_argument("--records", type=int, default=BATCH * 16)
    parser.add_argument("--exit-in-evaluation", action="store_true",
                        help="the process exits at once inside the run's final evaluation")
    parser.add_argument("--block-after", type=int,
                        help="batches to hand out before waiting to be killed")
    parser.add_argument("--notify", help="the FIFO told once the source blocks with its checkpoints landed")
    parser.add_argument("--plane-codec", action="store_true",
                        help="fit's checkpoints coded in planes (`PlaneCodec`), each leaf of 1 KiB or more")
    parser.add_argument("--fail-local-save", type=int,
                        help="this process's local save at this step fails in the background, as "
                             "orbax's tmp directory creation once did (FileExistsError)")
    parser.add_argument("--full-local", type=int,
                        help="the last process's disk has no room for its local copy of this step")
    parser.add_argument("--killed-local", type=int,
                        help="every process is killed as it writes its local copy of this step")
    parser.add_argument("--tokens", help="the committed token store the run trains on")
    parser.add_argument("--held-tokens", help="the committed token store it validates on")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--part", default="0", help="i: whole_validation's part of the objectives (`POOLED`)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--elastic", action="store_true",
                        help="read the training records through a compiled global order, whose "
                             "saved position is a global record count")
    parser.add_argument("--mounts", help="the directory under which each process mounts the records' file at "
                                         "its own path (`mounted_loader`)")
    parser.add_argument("--release", help="the decision release decision_publish places and publishes")
    parser.add_argument("--online", help="host:port of the server whose urls the records are fetched from "
                                         "(`online_loader`)")
    parser.add_argument("--refusal", action="store_true",
                        help="fit reports the ValueError it is refused with instead of raising it")
    parser.add_argument("--replicated", action="store_true",
                        help="the records filtered and read elastically (`replicated_loader`)")
    parser.add_argument("--shared", action="store_true",
                        help="each process fetches its own share of the shuffled catalog (`online_pipeline`)")
    parser.add_argument("--profile-dir", help="directory the scheduled profile window writes")
    parser.add_argument("--cell", help="read,cache|nocache|published,rejecting|all,packed|rows for the "
                                       "matrix mode")
    parser.add_argument("--prepared", help="the cache holding a published matrix cell's generation")
    return parser.parse_args(argv)

def main(argv=None) -> None:
    serve_mode(MODES, parse_args(argv))


if __name__ == "__main__":
    main()
