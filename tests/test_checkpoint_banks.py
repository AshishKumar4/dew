"""A run's checkpoint read back bank by bank: the store holds the trained layers, and loading it
again runs the programs the first load compiled."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from steady_state import steady_state

from dew.batch import FROZEN
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory
from dew.inference.banks import CheckpointBanks, bank_sites, banked, spread
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import group_layers
from dew.objectives.lm import LMObjective
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

# Every test here compares a run's checkpoint, placed and read back bank by bank, with the run's own state,
# bit for bit: no check-1 site, its programs compiled where its run reaches them (rows 11419-11422).
pytestmark = pytest.mark.compiles_at_run(
    reason="a run's checkpoint placed and read back bank by bank against its state, bit for bit: no check-1 "
           "site")

DEVICE = Layout(min_shard=1, tolerance=1.)
HOST = Layout(host=("variables",), min_shard=1, tolerance=1.)
ROWS = [{"text": (np.arange(9, dtype=np.int32) + index) % 16} for index in range(8)]


def decoder(**overrides):
    fields = {"vocab_size": 16, "emb_features": 8, "num_layers": 4, "num_heads": 2, "mlp_features": 16,
              "max_seq_len": 8, "dtype": "float32"}
    return CausalTransformer(**{**fields, **overrides})


def trained(directory, objective, layout):
    """One checkpointed step of `objective` under `layout`; returns the state it ends with."""
    checkpoints = Checkpoints(str(directory))
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                      advanced=TrainerAdvanced(layout=layout),
                      checkpoints=checkpoints)
    data = Memory(ROWS).shuffle().repeat().batch(jax.device_count()).read("memory").loading(
        Loading(workers=0))
    state = trainer.fit(data, steps=1, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    return state


@pytest.mark.usefixtures("scanned_stacks")
def test_a_trees_banks_spread_back_into_its_rows():
    """`banked` moves each scanned run's leaves its rows all hold into one bank under the run's name,
    a leaf only some rows hold kept per layer, and tells `release` each row leaf it replaced; `spread`
    reads the tree back row for row: the one pair a host layout's frozen collection, its placement and
    a checkpoint's template take."""
    model = decoder(bank_layers=2)
    drawn = nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    variables = jax.device_get(drawn)["params"]
    tree = {name: dict(value) if name.startswith("layers_") else value for name, value in variables.items()}
    # A leaf one row holds alone, as a frozen collection under a partial freeze does.
    tree["layers_1"] = {**tree["layers_1"], "extra": np.ones(3, np.float32)}
    released = []
    packed = banked(tree, bank_sites(model, {"params": variables}), lambda rows, path: np.stack(rows),
                    lambda namespace, index, keys, bank: released.append((index, keys)))
    groups = {name: layers for name in packed
              if (layers := group_layers(name)) is not None and len(layers) > 1}
    assert groups and packed["layers_1"] == {"extra": tree["layers_1"]["extra"]}
    assert {index for index, _ in released} == {index for layers in groups.values() for index in layers}
    back = spread(packed)
    assert jax.tree.structure(back) == jax.tree.structure(tree)
    for actual, expected in zip(jax.tree.leaves(back), jax.tree.leaves(tree), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("memory", ["device", "pinned_host"])
@pytest.mark.parametrize("leading", [(4,), (2, 2)], ids=["rows", "stages-of-rows"])
def test_rows_from_another_mesh_stack_into_a_staged_bank_each_on_its_own_stage(memory, leading):
    """Rows a run left on another mesh (its devices in another order) stack into a bank split by stage on
    its leading axis, or on both of two leading axes (`placed_stack`), in device memory or the host's, as
    their stack is, each row laid on its own part's devices alone (`owned_row`), so no stage holds another's
    rows (row 20834: each row moved onto the whole mesh, its stage partition dropped, every stage holding
    every row; row 21012: two leading axes split, each stage's rows stacked on its first row's device)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.inference.banks import owned_row, owned_stack, placed_stack

    devices = np.asarray(jax.devices()[:4])
    bank = Mesh(devices.reshape(2, 2), ("stage", "fsdp"))
    source = Mesh(devices[::-1].reshape(4), ("data",))
    rows = [jax.device_put(np.arange(8 * 4, dtype=np.float32).reshape(8, 4) + 100 * index,
                           NamedSharding(source, P("data"))) for index in range(4)]
    sharding = NamedSharding(bank, P("stage", "fsdp"), memory_kind=memory)
    stacked = placed_stack(rows, sharding, leading)
    np.testing.assert_array_equal(
        np.asarray(stacked), np.stack([np.asarray(row) for row in rows]).reshape(*leading, 8, 4))
    assert stacked.sharding == sharding
    owned = [owned_row(row, number, sharding, leading) for number, row in enumerate(rows)]
    parts = sharding.devices_indices_map(stacked.shape)
    for place, row, laid in zip(np.ndindex(*leading), rows, owned, strict=True):
        holding = {device for device, part in parts.items()
                   if all(at in range(*cut.indices(size)) for at, cut, size in zip(
                       place, part[:len(leading)], leading, strict=True))}
        assert laid.sharding.device_set == holding, (place, laid.sharding)
        np.testing.assert_array_equal(np.asarray(laid), np.asarray(row))
    if memory == "device":
        # Rows on their own stages' devices already stack there, none moved between devices, and stay whose
        # they were; a restore's are given up to the bank (row 20967: one assembly, borrowing or taking).
        with jax.transfer_guard_device_to_device("disallow_explicit"):
            restacked = placed_stack(owned, sharding, leading)
            assert not any(row.is_deleted() for row in owned)
            taken = owned_stack(owned, sharding, leading, donated=True)
            assert all(row.is_deleted() for row in owned)
        for bank_of in (restacked, taken):
            np.testing.assert_array_equal(np.asarray(bank_of), np.asarray(stacked))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_run_places_bank_by_bank_and_again_on_the_programs_it_compiled(tmp_path):
    """A stack of two runs of two layers each: each bank the source places is its layers of the
    trained state stacked, and a second load stacks them with the program the first compiled."""
    model = decoder(bank_layers=2)
    state = trained(tmp_path / "run", LMObjective(model, 8, head_chunks=1), DEVICE)
    mesh = MeshSpec().build()
    first = CheckpointBanks(str(tmp_path / "run")).place(model, mesh=mesh, layout=DEVICE)
    with steady_state(allow=("host_to_device",)):
        second = CheckpointBanks(str(tmp_path / "run")).place(model, mesh=mesh, layout=DEVICE)
    params = state.variables["params"]
    assert sorted(name for name in first["params"] if group_layers(name)) == ["layers_0_1", "layers_2_3"]
    for name, layers in (("layers_0_1", (0, 1)), ("layers_2_3", (2, 3))):
        stacked = jax.tree.map(lambda *rows: np.stack(rows), *(params[f"layers_{index}"] for index in layers))
        for want, got, again in zip(jax.tree.leaves(stacked), jax.tree.leaves(first["params"][name]),
                                    jax.tree.leaves(second["params"][name]), strict=True):
            np.testing.assert_array_equal(np.asarray(got), want)
            np.testing.assert_array_equal(np.asarray(again), want)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_cpu_owned_run_reads_its_frozen_banks_into_rows_again_on_the_programs_it_compiled(tmp_path):
    """A LoRA run whose frozen base the CPU owns stores that base banked. Reading the run's
    variables cuts each bank into the rows of its layers, those of the trained state, and a second
    read cuts them with the program the first compiled."""
    base = decoder()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    objective = LMObjective(adapter.model, 8, head_chunks=1, ema_decay=None,
                            variables=jax.tree.map(np.asarray, adapter.variables))
    state = trained(tmp_path / "run", objective, HOST)
    assert any(len(group_layers(name) or ()) > 1 for name in state.variables[FROZEN])
    expected = spread(jax.device_get(state.variables[FROZEN]))
    first = Checkpoints(str(tmp_path / "run")).variables(ema=False)
    with steady_state(allow=("host_to_device",)):
        second = Checkpoints(str(tmp_path / "run")).variables(ema=False)
    assert sorted(first[FROZEN]) == sorted(expected)
    assert {f"layers_{index}" for index in range(4)} <= set(expected)
    for want, got, again in zip(jax.tree.leaves(expected), jax.tree.leaves(first[FROZEN]),
                                jax.tree.leaves(second[FROZEN]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), want)
        np.testing.assert_array_equal(np.asarray(again), want)
    # Read onto the host, its banks cut into the same rows, as host arrays.
    host = Checkpoints(str(tmp_path / "run")).variables(ema=False, on_host=True)
    assert sorted(host[FROZEN]) == sorted(expected)
    for want, got in zip(jax.tree.leaves(expected), jax.tree.leaves(host[FROZEN]), strict=True):
        assert isinstance(got, np.ndarray)
        np.testing.assert_array_equal(got, want)
