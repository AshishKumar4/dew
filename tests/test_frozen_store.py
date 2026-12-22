"""A run writes each variables collection but `params` once, by content (`dew.checkpoints.FROZEN_STORE`)."""

from __future__ import annotations

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from etils import epath
from model_support import attending, compiled_init

from dew.batch import FROZEN
from dew.checkpoints import FROZEN_STORE, Checkpoints
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.lora import Adapter, LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import Trainer

LOADING = Loading(workers=0, threads=1, read_buffer=1)


def records(rows):
    """`rows` as a run reads them: shuffled, repeated, in batches of eight."""
    return compile(Memory(rows).shuffle(0).repeat().batch(8), read="memory", loading=LOADING)


def model():
    return CausalTransformer(vocab_size=16, emb_features=32, num_layers=2, num_heads=2,
                             mlp_features=64, max_seq_len=16, dtype="float32")


def adapted_run(directory, steps: int, *, keep: int = 3) -> tuple[Trainer, Checkpoints, object]:
    """A LoRA run of `steps` steps, each checkpointed, and the state it ends with."""
    base = model()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, compiled_init(base, jax.random.key(0), jnp.zeros((1, 8), jnp.int32)), key=1)
    objective = LMObjective(adapter.model, seq_len=8, ema_decay=None, variables=adapter.variables)
    rows = [{"text": (np.arange(9, dtype=np.int32) + index) % 16} for index in range(16)]
    checkpoints = Checkpoints(str(directory), keep=keep)
    trainer = Trainer(objective, optax.sgd(1.0), key=0, checkpoints=checkpoints)
    state = trainer.fit(records(rows), steps=steps, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    return trainer, checkpoints, state


def recorded(checkpoints: Checkpoints, step: int) -> dict:
    """The digest of each collection the step at `step` holds in the store, by tree."""
    return checkpoints._open().metadata(step).custom_metadata["frozen"]


@attending("xla")
def test_a_lora_run_writes_its_frozen_base_once_and_each_step_holds_its_factors(tmp_path):
    """Three checkpoints of a LoRA run record one digest for the base under
    `frozen`, written once to the store, and each step's written tree holds
    the factors alone of the variables. File sizes are no measure of that:
    Orbax's own files vary from run to run (ledger 525)."""
    _, checkpoints, state = adapted_run(tmp_path / "run", 3)
    root = epath.Path(checkpoints.directory)
    store = sorted(path.name for path in (root / FROZEN_STORE).iterdir())
    steps = [entry.name for entry in root.iterdir() if entry.name.isdigit()]
    assert sorted(steps) == ["1", "2", "3"]
    assert [recorded(checkpoints, int(step)) for step in sorted(steps)] == [
        {"variables": {FROZEN: store[0]}}] * 3
    assert len(store) == 1
    held = checkpoints.stored(3)["variables"]
    assert set(held) == {"params", FROZEN}
    written = checkpoints._open().metadata(3).item_metadata["model"].tree["variables"]
    names = {path[-1].key for path, _ in jax.tree_util.tree_flatten_with_path(written)[0]}
    assert names == {"lora_A", "lora_B"}
    restored, _ = checkpoints.restore()
    for saved, back in zip(jax.tree.leaves(state.variables), jax.tree.leaves(restored["variables"]),
                           strict=True):
        np.testing.assert_array_equal(np.asarray(saved), np.asarray(back))


@attending("xla")
def test_a_resume_from_the_store_trains_on_bitwise_as_an_uninterrupted_run(tmp_path):
    """Two steps, a resume and a third land where three uninterrupted steps
    do, every leaf of the state bitwise."""
    _, _, whole = adapted_run(tmp_path / "whole", 3)
    adapted_run(tmp_path / "resumed", 2)
    _, _, resumed = adapted_run(tmp_path / "resumed", 3)
    for left, right in zip(jax.tree.leaves((whole.variables, whole.opt_state)),
                           jax.tree.leaves((resumed.variables, resumed.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


@attending("xla")
def test_a_stored_collection_whose_content_changed_is_refused(tmp_path):
    """The store's copy of the base, rewritten with one weight moved, no
    longer has the digest the step recorded, and the restore says so."""
    _, checkpoints, _ = adapted_run(tmp_path / "run", 1)
    digest = recorded(checkpoints, 1)["variables"][FROZEN]
    path = epath.Path(checkpoints.directory) / FROZEN_STORE / digest
    checkpointer = ocp.PyTreeCheckpointer()
    tree = checkpointer.restore(path)
    leaf = jax.tree.leaves(tree)[0]
    moved = jax.tree.unflatten(jax.tree.structure(tree),
                               [np.asarray(leaf) + 1, *map(np.asarray, jax.tree.leaves(tree)[1:])])
    shutil.rmtree(str(path))
    checkpointer.save(path, moved)
    with pytest.raises(ValueError):
        checkpoints.restore()


@attending("xla")
def test_part_of_a_stored_collection_restores_as_a_bank_reader_asks_for_it(tmp_path):
    """A template naming one layer of the stored frozen base, as a bank reader's
    does, reads that layer alone, equal to the whole read's; the content
    check stays with the whole read."""
    _, checkpoints, _ = adapted_run(tmp_path / "run", 1)
    stored = checkpoints.stored()["variables"]
    whole, _ = checkpoints.restore({"variables": stored})
    layer = {FROZEN: {"layers_0": stored[FROZEN]["layers_0"]}}
    part, _ = Checkpoints(str(tmp_path / "run")).restore({"variables": layer})
    assert jax.tree.structure(part["variables"]) == jax.tree.structure(layer)
    read = dict(jax.tree_util.tree_leaves_with_path(whole["variables"]))
    for path, leaf in jax.tree_util.tree_leaves_with_path(part["variables"]):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(read[path]))


@attending("xla")
def test_the_adapter_and_its_task_load_from_a_run_whose_base_is_stored_once(tmp_path):
    """`Adapter.from_run` reads the factors and the stored base back, and
    computes what the trained adapter computes."""
    trainer, _, state = adapted_run(tmp_path / "run", 2)
    rebuilt = Adapter.from_run(tmp_path / "run")
    tokens = jnp.arange(1, 9)[None, :]
    np.testing.assert_array_equal(np.asarray(rebuilt.model.apply(rebuilt.variables, tokens)),
                                  np.asarray(trainer.objective.model.apply(state.variables, tokens)))


RETYPED = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from dew.checkpoints import Checkpoints
from dew.batch import FROZEN
from dew.training import MeshSpec

mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
run = Checkpoints(sys.argv[1])
stored = run.stored()["variables"]
host, _ = run.restore()

def typed(leaf, shape=None):
    shape = leaf.shape if shape is None else shape
    split = P("fsdp") if shape and shape[0] % 2 == 0 else P()
    return jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(mesh, split))

def refused(template):
    try:
        Checkpoints(sys.argv[1]).restore(template)
    except ValueError:
        return True
    return False

template = {"step": jax.ShapeDtypeStruct((), jnp.float32, sharding=NamedSharding(mesh, P())),
            "variables": jax.tree.map(typed, stored)}
restored, _ = run.restore(template)
leaves = jax.tree.leaves(restored["variables"])
wanted = jax.tree.leaves(template["variables"])
frozen = stored[FROZEN]
layer = next(iter(frozen))
kernel = jax.tree_util.tree_leaves_with_path(frozen)[0]
reshaped = jax.tree_util.tree_map_with_path(
    lambda path, leaf: typed(leaf, leaf.shape[::-1]) if path == kernel[0] else typed(leaf), frozen)
factor = jax.tree_util.tree_leaves_with_path(stored["params"])[0]
print(json.dumps({
    "typed": all(leaf.dtype == want.dtype and leaf.sharding == want.sharding
                 for leaf, want in zip(leaves, wanted, strict=True)),
    "step": restored["step"].dtype == jnp.float32,
    "values": all(np.array_equal(np.asarray(leaf, np.float32),
                                 np.asarray(jnp.asarray(back, jnp.bfloat16), np.float32))
                  for leaf, back in zip(leaves, jax.tree.leaves(host["variables"]), strict=True)),
    "lacking": refused({"variables": {FROZEN: {**frozen, "layers_9": frozen[layer]}}}),
    "frozen_shape": refused({"variables": {FROZEN: reshaped}}),
    "step_shape": refused({"variables": {"params": jax.tree_util.tree_map_with_path(
        lambda path, leaf: typed(leaf, leaf.shape[::-1]) if path == factor[0] else typed(leaf),
        stored["params"])}}),
}))
"""


@attending("xla")
def test_a_run_restores_in_a_new_process_onto_another_mesh_and_dtype(tmp_path):
    """A LoRA run's checkpoint read by a new process onto a two-device fsdp
    mesh in bf16: the step's leaves and the store's frozen base come back in
    the template's dtype and placement, scalars too, with the stored values;
    a template asking the store for a collection's missing layer, or either
    path for a leaf in another shape, is refused."""
    import json
    import subprocess
    import sys

    from process_support import worker_env

    adapted_run(tmp_path / "run", 2)
    done = subprocess.run([sys.executable, "-c", RETYPED, str(tmp_path / "run")], capture_output=True,
                          text=True, check=False, env=worker_env(2))
    assert done.returncode == 0, done.stderr[-3000:]
    read = json.loads(done.stdout.strip().splitlines()[-1])
    outcomes = ("typed", "step", "values", "lacking", "frozen_shape", "step_shape")
    assert read == dict.fromkeys(outcomes, True), read
