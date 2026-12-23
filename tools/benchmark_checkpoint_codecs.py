#!/usr/bin/env python3
"""What Dew's checkpoint codecs cost on a large training state, and what compressing across arrays or
across steps would save beside them (row 19772).

Builds a decoder's state as a run holds it after `steps` AdamW updates: its float32 weights, initialized as
`CausalTransformer` initializes them, and the two moments of real gradients of its next-token loss over
random tokens, each array sharded over the process's devices along its first axis they divide, as a run's
fully sharded state lies. Each codec (`dew.checkpoints._handlers.codec_for`) then writes it through
`Checkpoints.save`, reads it back part by part through `Checkpoints.restore`, every array compared bit for
bit with the state, and deletes it before the next: one codec's files on the disk at a time, and no more of
the state read back at once than its largest part.

Beside the codecs, on the exponent planes (`dew.checkpoints._planes.split_planes`) of a few of its arrays,
it reports what each candidate for compressing beyond one array at a time would store:

- `chunk`: Zstd-1 on each chunk alone, as the planes codec stores it (a chunk is the shard a device holds);
- `dictionary`: Zstd-1 with one dictionary, trained on the other half of the arrays' planes;
- `entropy`: the order-0 entropy of each chunk, what an ideal coder of each chunk's own byte counts stores;
- `shared_table`: one table for every array, the cross-entropy of each chunk under their pooled counts;
- `small_chunks`: the same four over 256 KiB chunks, where a dictionary or a shared table gains most;
- `delta`: each array's planes against the step before as Dew stores an average beside its weights
  (`_delta_planes`, ZigZag of the order-preserving integers), Zstd-1 on each plane.

Usage, on a node's CPU whose memory holds the state about one and a half times:

    XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu PYTHONPATH=src \\
        python tools/benchmark_checkpoint_codecs.py --preset 7b --directory "$TMPDIR/codecs" \\
        --out "$ARMADA_ARTIFACTS/codecs.json"
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro
import zstandard as zstd
from flax.linen import meta
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from dew.checkpoints import Checkpoints
from dew.checkpoints._handlers import codec_for
from dew.checkpoints._planes import split_planes
from dew.checkpoints._state_trees import _delta_planes
from dew.nn.backbones.causal_transformer import CausalTransformer

if TYPE_CHECKING:
    from collections.abc import ByteString


class Decoder(NamedTuple):
    num_layers: int
    emb_features: int
    num_heads: int
    head_dim: int
    mlp_features: int
    vocab_size: int


PRESETS = {
    "tiny": Decoder(2, 64, 2, 32, 128, 256),
    "7b": Decoder(32, 4096, 32, 128, 11008, 32000),
    "35b-widths": Decoder(9, 8192, 64, 128, 22016, 32000),
}
"""Decoders the state is built for: a 7B Llama's shapes (6.7B weights, 81 GB of float32 weights and moments)
and a 35B decoder's widths over 9 of its layers (7.5B weights, 90 GB), whose arrays and shards are the
35B's, fewer of them. Building one holds its gradients and one array's update beside the state, about 1.6
times the state at its peak."""

ADAMW = {"b1": 0.9, "b2": 0.95, "eps": 1e-8, "learning_rate": 3e-4, "weight_decay": 0.1}
SMALL_CHUNK = 256 * 1024
DICTIONARY_BYTES = 112640
"""Zstd's own default dictionary size (`zstd --train`'s `--maxdict`)."""
SAMPLE_BYTES = 4096
"""The pieces of exponent plane the dictionary is trained on, thousands of them as Zstd's trainer asks."""


@dataclasses.dataclass(frozen=True)
class Measured:
    preset: str = "7b"
    directory: Path = Path("/tmp/dew-codecs")
    out: Path = Path("codecs.json")
    codecs: tuple[str, ...] = ("plane", "blosc", "zstd")
    steps: int = 2
    tokens: int = 16
    analysed: int = 9
    """How many arrays the candidates are measured on: the embedding, and one layer's arrays, of the
    weights and of each moment."""
    seed: int = 0


def built(preset: str, steps: int, tokens: int, seed: int, analysed: int):
    """The state after `steps` AdamW updates (`ADAMW`, optax's arithmetic leaf by leaf, so no more than one
    array is held twice), and the analysed arrays as the update before the last left them."""
    shape = PRESETS[preset]
    model = CausalTransformer(num_layers=shape.num_layers, emb_features=shape.emb_features,
                              num_heads=shape.num_heads, head_dim=shape.head_dim,
                              mlp_features=shape.mlp_features, vocab_size=shape.vocab_size,
                              max_seq_len=tokens, dtype="float32")
    key = jax.random.key(seed)

    def batch(step: int) -> jax.Array:
        return jax.random.randint(jax.random.fold_in(key, step), (1, tokens + 1), 0, shape.vocab_size)

    params = meta.unbox(jax.jit(model.init)(key, batch(0)[:, :-1])["params"])

    def loss(weights, rows):
        logits = jnp.asarray(model.apply({"params": weights}, rows[:, :-1]))
        return optax.softmax_cross_entropy_with_integer_labels(logits, rows[:, 1:]).mean()

    gradient = jax.jit(jax.grad(loss))
    b1, b2, eps = ADAMW["b1"], ADAMW["b2"], ADAMW["eps"]

    @jax.jit
    def updated(weight, mu, nu, grad, count):
        mu = b1 * mu + (1 - b1) * grad
        nu = b2 * nu + (1 - b2) * grad * grad
        step = (mu / (1 - b1 ** count)) / (jnp.sqrt(nu / (1 - b2 ** count)) + eps)
        return weight - ADAMW["learning_rate"] * (step + ADAMW["weight_decay"] * weight), mu, nu

    leaves, tree = jax.tree.flatten(params)
    del params
    moments = [jnp.zeros_like(leaf) for leaf in leaves], [jnp.zeros_like(leaf) for leaf in leaves]
    before: dict[str, np.ndarray] = {}
    for step in range(1, steps + 1):
        if step == steps:
            before = {name: np.array(leaf) for name, leaf in _analysed(
                tree.unflatten(leaves), tree.unflatten(moments[0]), tree.unflatten(moments[1]),
                analysed).items()}
        grads = jax.tree.leaves(gradient(tree.unflatten(leaves), batch(step)))
        # Leaf by leaf, each array replaced as its update lands: the state is never held twice.
        for at, grad in enumerate(grads):
            leaves[at], moments[0][at], moments[1][at] = updated(leaves[at], moments[0][at], moments[1][at],
                                                                 grad, step)
            grads[at] = None
        del grads
    params, mu, nu = (tree.unflatten(held) for held in (leaves, *moments))
    return {"variables": {"params": params}, "opt_state": {"mu": mu, "nu": nu}}, before


def _analysed(params, mu, nu, count: int) -> dict[str, jax.Array]:
    """The arrays the candidates are measured on, by name: the largest of the weights' and of each moment's
    leaves, `count` in all, a stack of layers' first layer alone."""
    named = {}
    for role, held in (("params", params), ("mu", mu), ("nu", nu)):
        leaves = sorted(jax.tree_util.tree_leaves_with_path(held), key=lambda pair: -pair[1].size)
        for path, leaf in leaves[:max(1, count // 3)]:
            named[f"{role}{jax.tree_util.keystr(path)}"] = leaf[0] if leaf.ndim > 2 else leaf
    return named


def sharded(leaves: list, mesh: Mesh) -> None:
    """Each of `leaves` replaced by itself split along the first axis the mesh's devices divide, one at a
    time, so the state is never held twice."""
    devices = mesh.devices.size
    for at, leaf in enumerate(leaves):
        axis = next((axis for axis, size in enumerate(leaf.shape) if size % devices == 0), None)
        spec = PartitionSpec() if axis is None else PartitionSpec(*([None] * axis), "fsdp")
        leaves[at] = jax.device_put(leaf, NamedSharding(mesh, spec))
        del leaf


def _bytes_under(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


_SAME = jax.jit(lambda left, right: jnp.all(
    jax.lax.bitcast_convert_type(left, jnp.uint32) == jax.lax.bitcast_convert_type(right, jnp.uint32)))


def written(state, codec_name: str, directory: Path) -> dict:
    """`state` saved and read back in `codec_name`, a part at a time (`_parts`: the weights, each moment),
    the seconds and bytes each took summed, and whether every array read back bit for bit; each part's files
    deleted before the next. A save copies what it writes to host memory (`Checkpoints.save`), on a CPU a
    second copy of the state beside it: a part at a time, that copy is a part's."""
    root = directory / codec_name
    totals = dict.fromkeys(("stored_bytes", "save_returned_seconds", "written_seconds", "restored_seconds"),
                           0.0)
    same = True
    for part, tree in _parts(state):
        held = root / "-".join(part)
        shutil.rmtree(held, ignore_errors=True)
        checkpoints = Checkpoints(str(held), codec=codec_for(codec_name))
        began = time.perf_counter()
        checkpoints.save(1, _nested(part, tree))
        returned = time.perf_counter()
        checkpoints.wait()
        landed = time.perf_counter()
        totals["save_returned_seconds"] += returned - began
        totals["written_seconds"] += landed - began
        totals["stored_bytes"] += _bytes_under(held)
        template = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), tree)
        began = time.perf_counter()
        read = jax.block_until_ready(_inside(Checkpoints(str(held), codec=codec_for(codec_name)).restore(
            _nested(part, template), 1)[0], part))
        totals["restored_seconds"] += time.perf_counter() - began
        same &= all(bool(_SAME(left, right)) for left, right in
                    zip(jax.tree.leaves(tree), jax.tree.leaves(read), strict=True))
        del read
        shutil.rmtree(held, ignore_errors=True)
    raw = sum(leaf.nbytes for leaf in jax.tree.leaves(state))
    return {"codec": codec_name, "raw_bytes": raw, **totals, "ratio": totals["stored_bytes"] / raw,
            "write_gb_per_second": raw / totals["written_seconds"] / 1e9,
            "restore_gb_per_second": raw / totals["restored_seconds"] / 1e9, "bit_exact": same}


def _parts(state) -> list[tuple[tuple[str, ...], object]]:
    """The state's parts read back one at a time: each moment and the weights, by path."""
    return [(("variables", "params"), state["variables"]["params"]),
            (("opt_state", "mu"), state["opt_state"]["mu"]), (("opt_state", "nu"), state["opt_state"]["nu"])]


def _nested(path: tuple[str, ...], leaf) -> dict:
    for name in reversed(path):
        leaf = {name: leaf}
    return leaf


def _inside(tree: Mapping, path: tuple[str, ...]):
    for name in path:
        tree = tree[name]
    return tree


def _entropy_bytes(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    share = counts[counts > 0] / total
    return float(-(counts[counts > 0] * np.log2(share)).sum() / 8)


def _cross_entropy_bytes(counts: np.ndarray, pooled: np.ndarray) -> float:
    share = (pooled + 1) / (pooled + 1).sum()
    return float(-(counts * np.log2(share)).sum() / 8)


def _chunks(plane: np.ndarray, shards: int, size: int | None) -> list[bytes]:
    flat = plane.reshape(-1).view(np.uint8)
    step = math.ceil(flat.size / shards) if size is None else size
    return [flat[at:at + step].tobytes() for at in range(0, flat.size, step)]


def candidates(arrays: Mapping[str, np.ndarray], before: Mapping[str, np.ndarray], shards: int) -> dict:
    """Each candidate's stored bytes over the arrays' exponent planes, as shares of their raw bytes (the
    module's docstring)."""
    compressor = zstd.ZstdCompressor(level=1)
    exponents = {name: dict(split_planes(array))["exp"] for name, array in arrays.items()}
    names = sorted(exponents)
    trained_on, measured_on = names[::2], names[1::2]
    report: dict = {"arrays": {name: list(arrays[name].shape) for name in names}}
    pieces: list[ByteString] = [chunk for name in trained_on
                                for chunk in _chunks(exponents[name], shards, SAMPLE_BYTES)]
    samples = pieces[::max(1, len(pieces) // 4000)]
    # Zstd's guidance for its trainer (zdict.h): samples about a hundred times the dictionary's size.
    dictionary = zstd.train_dictionary(min(DICTIONARY_BYTES, sum(map(len, samples)) // 100), samples)
    with_dictionary = zstd.ZstdCompressor(level=1, dict_data=dictionary)
    pooled = np.zeros(256, np.int64)
    for name in names:
        pooled += np.bincount(exponents[name].reshape(-1), minlength=256)
    for label, size in (("chunks", None), ("small_chunks", SMALL_CHUNK)):
        totals = dict.fromkeys(("raw", "chunk", "dictionary", "entropy", "shared_table"), 0.0)
        for name in measured_on:
            for chunk in _chunks(exponents[name], shards, size):
                counts = np.bincount(np.frombuffer(chunk, np.uint8), minlength=256)
                totals["raw"] += len(chunk)
                totals["chunk"] += len(compressor.compress(chunk))
                totals["dictionary"] += len(with_dictionary.compress(chunk))
                totals["entropy"] += _entropy_bytes(counts)
                totals["shared_table"] += _cross_entropy_bytes(counts, pooled)
        report[label] = {key: value / totals["raw"] for key, value in totals.items() if key != "raw"}
        report[label]["exponent_bytes"] = totals["raw"]

    def stored(plane: np.ndarray) -> int:
        # A plane Zstd does not shrink is stored raw, as the planes codec bypasses it.
        raw = np.ascontiguousarray(plane).tobytes()
        return min(len(raw), len(compressor.compress(raw)))

    planes_alone = planes_delta = whole = 0
    for name in names:
        delta = np.asarray(_delta_planes(jnp.asarray(arrays[name]), jnp.asarray(before[name]), "zigzag"))
        whole += arrays[name].nbytes
        planes_alone += sum(stored(plane) for _, plane in split_planes(arrays[name]))
        planes_delta += sum(stored(plane) for plane in delta)
    report["delta"] = {"planes_alone": planes_alone / whole, "against_step_before": planes_delta / whole}
    return report


def main(options: Measured) -> None:
    mesh = Mesh(np.array(jax.devices()), ("fsdp",))
    began = time.perf_counter()
    state, before = built(options.preset, options.steps, options.tokens, options.seed, options.analysed)
    leaves, tree = jax.tree.flatten(state)
    del state
    sharded(leaves, mesh)
    state, leaves = tree.unflatten(leaves), None
    report = {"preset": options.preset, "shape": PRESETS[options.preset]._asdict(),
              "devices": mesh.devices.size, "steps": options.steps,
              "built_seconds": time.perf_counter() - began,
              "weights": sum(leaf.size for leaf in jax.tree.leaves(state["variables"]))}
    print(json.dumps(report), flush=True)
    params, opt = state["variables"]["params"], state["opt_state"]
    arrays = {name: np.asarray(leaf) for name, leaf in
              _analysed(params, opt["mu"], opt["nu"], options.analysed).items()}
    report["candidates"] = candidates(arrays, before, mesh.devices.size)
    del arrays, before
    print(json.dumps(report["candidates"]), flush=True)
    report["codecs"] = []
    for codec_name in options.codecs:
        report["codecs"].append(written(state, codec_name, options.directory))
        print(json.dumps(report["codecs"][-1]), flush=True)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(report, indent=1))
    if not all(codec["bit_exact"] for codec in report["codecs"]):
        sys.exit("a codec read the state back otherwise than it was written")


if __name__ == "__main__":
    main(tyro.cli(Measured))
