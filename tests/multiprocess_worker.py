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
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.experimental import multihost_utils
from matrix_support import MATRIX_RECORDS, matrix_prefix, published_matrix
from pool_records import (
    BATCH,
    RES,
    batch_records,
    elastic_loader,
    indexed_loader,
    mounted_loader,
    online_loader,
    replicated_loader,
)
from process_support import (
    compiled_while,
    grid_refusals,
    placement_axes,
    refusal,
    serve_mode,
    split_by,
    worker_parser,
)
from rl_support import pooled_rollout

from dew.data import Loading
from dew.data.dataset import DataPartition, Loader
from dew.distributed.batches import shard_batch
from dew.inference.images import Images
from dew.telemetry.records import RECORD_TYPES, EvaluationFailed
from dew.training import Checkpoints, Layout, MeshSpec, Trainer

# The test model's parameters are far below the production shard threshold, so
# the threshold is lowered; at the production value fsdp > 1 would replicate
# every parameter.
TINY = 256
SHARDED = Layout(min_shard=TINY)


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
        mesh=MeshSpec(fsdp=fsdp), layout=SHARDED,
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
        mesh=MeshSpec(fsdp=fsdp), layout=SHARDED,
        **{"checkpoints": Checkpoints(str(checkpoint_dir(checkpoint_base, name)), keep=4), **options})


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
                      mesh=MeshSpec(fsdp=args.fsdp_size), layout=SHARDED,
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
                      mesh=MeshSpec(fsdp=args.fsdp_size), layout=SHARDED,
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
                   layout=SHARDED, checkpoints=None, tracker=None)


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
                      layout=SHARDED, rollout=rollout)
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
        def _state_mesh(self):
            return (companion_mesh(self.device_mesh, transaction_devices)
                    if self.host_master else self.device_mesh)

    rows = np.arange(8, dtype=np.float32)
    local = np.array_split(rows, jax.process_count())[jax.process_index()]
    for name, host in (("resident", ()), ("host", ("variables",))):
        trainer = SeparateLanes(Coupled(), optax.chain(optax.clip_by_global_norm(.5), optax.sgd(.1)),
                          key=jax.random.key(0), mesh=MeshSpec(fsdp=2),
                          layout=Layout(host=host, min_shard=1, tolerance=1.))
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


MODES = {"matrix": mode_matrix,
         "host_training": mode_host_training, "streamed_refused": mode_streamed_refused,
         "overfull_straddled": mode_overfull_straddled,
         "whole_validation": mode_whole_validation,
         "topology": mode_topology, "data": mode_data,
         "packed": functools.partial(mode_data, packed=True),
         "inference_pipeline": mode_inference_pipeline,
         "rollout": mode_rollout,
         "steps": mode_steps, "fit": mode_fit, "validate": mode_validate,
         "tracked": mode_tracked, "pipeline": mode_pipeline,
         "pool_refusals": mode_pool_refusals}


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
