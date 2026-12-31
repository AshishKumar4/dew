"""A run's checkpoint read back bank by bank: the store holds the trained layers, and loading it
again runs the programs the first load compiled."""

import collections
import contextlib
import dataclasses
import shutil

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


def test_a_selection_keeps_the_empty_collections_it_names():
    """`banks.narrowed` keeps a collection its selection names empty, as a placement of a model's variables
    holds one (an empty `batch_stats`), so the narrowed tree and the placement pair leaf for leaf where a
    bank's variables are put on it; a subtree whose named leaves the tree lacks is still left out."""
    from dew.inference.banks import narrowed

    tree = {"params": {"kernel": np.ones(2, np.float32), "bias": np.zeros(2, np.float32)}, "batch_stats": {},
            "cache": {"value": np.zeros(2, np.float32)}}
    selection = {"params": {"kernel": None}, "batch_stats": {}, "cache": {"key": None}}
    kept = narrowed(tree, selection)
    assert jax.tree.structure(kept) == jax.tree.structure({"params": {"kernel": 0}, "batch_stats": {}})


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("explicit", [(), ("stage",)], ids=["auto", "explicit"])
@pytest.mark.parametrize("layout", ["staged", "mixed", "turned", "some"])
def test_a_stored_bank_is_read_onto_the_devices_that_hold_each_layer_asked_of_it(tmp_path, layout, explicit):
    """A run stored as one bank of five layers, read onto its layers apart (`cut_banks`): by one whose two
    stages split four of them and both hold the first; by one whose layers are whole on every device or split
    over them by turns (row 21053: all were read as the first was placed); by one whose layers lie by turns
    on two meshes of the same devices in two orders (row 21160: the digest's check marked both in one
    program, which JAX refuses); and by one that asks for two of
    them, of the first a leaf alone (row 21057: a bank whose first layer nothing asked was left unread). Each
    layer lies where its template places it, as stored, in the plane codec and in Orbax's own format (a leaf
    under the codec's least size) alike. Each device reads the layers it holds and no other's, and nothing
    moves between devices (row 20966's review: a bank its stages do not divide was read whole onto each, and
    every layer sent to every stage). Where every layer is asked the step's digest of the bank is checked over
    each once, the one both stages hold too, so a weight written over in it, or in one a stage holds alone, is
    refused. A run's step restores so, a packed matrix among its frozen layers."""
    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import FROZEN_STORE, _read
    from dew.checkpoints._handlers import _handler
    from dew.checkpoints._legacy import banked_read
    from dew.checkpoints._packed import _stored
    from dew.checkpoints._state_trees import _item_metadata
    from dew.nn.kernels.formats import NvFp4
    from dew.state import TrainState
    from dew.training.stages import stage_mesh

    drawn = np.random.default_rng(0)
    bank = {"kernel": drawn.normal(size=(5, 128, 64)).astype(np.float32),
            "scale": drawn.normal(size=(5, 8)).astype(np.float32)}
    mesh, turned = (MeshSpec(stage=2, fsdp=2, explicit=explicit).build(devices)
                    for devices in (jax.devices()[:4], jax.devices()[3::-1]))
    where = {"staged": {layer: NamedSharding(on, P("fsdp")) for layer, on in enumerate(
                 [mesh, *(stage_mesh(mesh, stage) for stage in (0, 0, 1, 1))])},
             "mixed": {layer: NamedSharding(mesh, P("fsdp") if layer % 2 else P()) for layer in range(5)},
             "turned": {layer: NamedSharding(turned if layer % 2 else mesh, P("fsdp")) for layer in range(5)},
             "some": {2: NamedSharding(mesh, P("fsdp")), 4: NamedSharding(mesh, P())}}[layout]
    template = {f"layers_{layer}": {
        name: jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype, sharding=on)
        for name, leaf in bank.items() if (layout, layer, name) != ("some", 2, "scale")}
        for layer, on in where.items()}
    with ocp.Checkpointer(_handler()) as checkpointer:
        checkpointer.save(tmp_path / "bank", args=ocp.args.PyTreeSave(
            {"layers_0_4": jax.tree.map(jnp.asarray, bank)}))
        stored = dict(_item_metadata(checkpointer.metadata(tmp_path / "bank")))
        asked, laid = banked_read(template, stored)
        read = checkpointer.restore(tmp_path / "bank", args=ocp.args.PyTreeRestore(
            item=stored, restore_args=jax.tree.map(lambda want: _read(want, want.dtype), asked)))
    for name, leaf in read["layers_0_4"].items():
        rows = collections.Counter(shard.device for array in leaf.arrays for shard in array.addressable_shards
                                   for _ in range(shard.data.shape[0]))
        assert rows == collections.Counter(device for layer in template.values() if name in layer
                                           for device in layer[name].sharding.device_set), name
    with jax.transfer_guard_device_to_device("disallow_explicit"):
        layers = laid(read)
    assert jax.tree.structure(layers) == jax.tree.structure(template)
    for layer in where:
        for name, leaf in layers[f"layers_{layer}"].items():
            assert leaf.sharding == template[f"layers_{layer}"][name].sharding, (layer, name)
            np.testing.assert_array_equal(np.asarray(leaf), bank[name][layer])

    # A run's step over the same bank, a packed matrix in it, whose stack holds one encoder digest for its
    # layers: each stage's restore takes its own rows of the matrix's words and scales too. And a float64 leaf
    # saved with x64 on, which a restore with it off reads on the host, each layer's cast on its own devices.
    packed = [NvFp4.quantized(jnp.asarray(kernel)) for kernel in bank["kernel"]]
    whole = {**bank, "wide": drawn.normal(size=(5, 8)),
             "packed": jax.tree.map(lambda *rows: np.stack([*map(np.asarray, rows)]), *packed)}
    one, head = jnp.asarray(1, jnp.int32), {"params": {"head": jnp.zeros(2)}}
    with jax.enable_x64(new_val=True):
        state = TrainState(step=one, microstep=one, updates=one, opt_state=(), ema=None, scale=None,
                           key=jax.random.key(0), window_size=one,
                           variables={**head, FROZEN: {"layers_0_4": jax.tree.map(jnp.asarray, whole)}})
        with Checkpoints(str(tmp_path / "run")) as checkpoints:
            checkpoints.save(1, state)
    asked = dataclasses.replace(state, variables={**head, FROZEN: {
        f"layers_{layer}": {**template[f"layers_{layer}"],
                            "wide": jax.ShapeDtypeStruct((8,), jnp.float32, sharding=on),
                            "packed": jax.tree.map(lambda leaf, on=on: jax.ShapeDtypeStruct(
                                leaf.shape, leaf.dtype, sharding=on if leaf.ndim else NamedSharding(
                                    on.mesh, P())), packed[0])}
        for layer, on in where.items()}})
    (entry,) = (tmp_path / "run" / FROZEN_STORE).iterdir()
    # A read of some layers alone cannot check the content the step's digest is of.
    for over in (None, 0, 4) if len(where) == 5 else (None,):
        if over is not None:
            shutil.rmtree(entry)
            written = {**whole, "scale": whole["scale"].copy()}
            written["scale"][over, 0] += 1
            with jax.enable_x64(new_val=True), ocp.Checkpointer(_handler()) as checkpointer:
                checkpointer.save(entry, args=ocp.args.PyTreeSave(
                    _stored({"layers_0_4": jax.tree.map(jnp.asarray, written)})))
        with contextlib.nullcontext() if over is None else pytest.raises(ValueError):
            restored, _ = Checkpoints(str(tmp_path / "run")).restore(asked, 1)
            for layer, on in where.items():
                held = restored.variables[FROZEN][f"layers_{layer}"]
                for got, want in ((held["kernel"], bank["kernel"][layer]), (held["packed"], packed[layer]),
                                  (held["wide"], whole["wide"][layer].astype(np.float32))):
                    assert jax.tree.structure(got) == jax.tree.structure(want)
                    for leaf, stored_leaf in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
                        assert leaf.sharding.device_set == on.device_set, layer
                        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(stored_leaf))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("apart", ["two orders", "two Explicit meshes"])
def test_a_state_no_one_program_reads_whole_saves_and_restores_as_it_lies(tmp_path, apart):
    """A state whose leaves lie by turns on two meshes of the same devices, in two orders or in one under
    other Explicit axes, as a run whose frozen rows were read onto another mesh holds it, is checked finite,
    its average written as differences from its weights, half its leaves lying on the other mesh from the
    weight each follows, its frozen store digested, and all of it read back where it lay, bit for bit; one
    holding a value that is not finite is refused (row 21160: each of the three handed both to one program,
    which JAX refuses)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.state import TrainState

    devices = jax.devices()[:4]
    placed = ([NamedSharding(MeshSpec(fsdp=4).build(each), P("fsdp")) for each in (devices, devices[::-1])]
              if apart == "two orders" else
              [NamedSharding(spec.build(devices), P(*spec.explicit))
               for spec in (MeshSpec(fsdp=4, explicit=("fsdp",)), MeshSpec(tensor=4, explicit=("tensor",)))])
    drawn = np.random.default_rng(0)

    def rows() -> dict:
        return {f"layers_{layer}": {"kernel": jax.device_put(
            drawn.normal(size=(64, 32)).astype(np.float32), placed[layer % 2])} for layer in range(4)}

    one, params = jnp.asarray(1, jnp.int32), rows()
    average = {f"layers_{layer}": {"kernel": jax.device_put(
        params[f"layers_{layer}"]["kernel"] * 1.0009765625, placed[(layer + layer // 2) % 2])}
        for layer in range(4)}
    state = TrainState(step=one, microstep=one, updates=one, opt_state=(), scale=None, key=jax.random.key(0),
                       window_size=one, variables={"params": params, FROZEN: rows()},
                       ema={"params": average})
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, state)
        spoiled = np.array(params["layers_1"]["kernel"])
        spoiled[0, 0] = np.nan
        broken = {**params, "layers_1": {"kernel": jax.device_put(spoiled, placed[1])}}
        with pytest.raises(RuntimeError):
            checkpoints.save(2, dataclasses.replace(state, variables={**state.variables, "params": broken}))
    restored, _ = Checkpoints(str(tmp_path / "run")).restore(state, 1)
    for held, saved in ((restored.variables, state.variables), (restored.ema, state.ema)):
        assert jax.tree.structure(held) == jax.tree.structure(saved)
        for got, want in zip(jax.tree.leaves(held), jax.tree.leaves(saved), strict=True):
            assert got.sharding == want.sharding
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=4)
def test_a_stored_banks_layer_its_template_does_not_place_lies_as_the_bank_was_saved(tmp_path):
    """A bank of three layers saved split over FSDP, read by a template that places the middle one, whole on
    two other devices, and neither other: those lie as a leaf no template places does, where the bank was
    saved, over all its devices (row 21094: on each process's first one, a part of a pool's run on each of its
    processes), in the plane codec and in Orbax's own format alike."""
    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import _read
    from dew.checkpoints._handlers import _handler
    from dew.checkpoints._legacy import banked_read
    from dew.checkpoints._state_trees import _item_metadata

    drawn = np.random.default_rng(0)
    bank = {"kernel": drawn.normal(size=(3, 128, 64)).astype(np.float32),
            "scale": drawn.normal(size=(3, 8)).astype(np.float32)}
    saved, asking = (MeshSpec(fsdp=2).build(jax.devices()[at:at + 2]) for at in (0, 2))
    where = {0: None, 1: NamedSharding(asking, P()), 2: None}
    template = {f"layers_{layer}": {name: jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype, sharding=on)
                                    for name, leaf in bank.items()} for layer, on in where.items()}
    with ocp.Checkpointer(_handler()) as checkpointer:
        checkpointer.save(tmp_path / "bank", args=ocp.args.PyTreeSave(
            {"layers_0_2": jax.device_put(bank, NamedSharding(saved, P(None, "fsdp")))}))
        stored = dict(_item_metadata(checkpointer.metadata(tmp_path / "bank")))
        asked, laid = banked_read(template, stored)
        layers = laid(checkpointer.restore(tmp_path / "bank", args=ocp.args.PyTreeRestore(
            item=stored, restore_args=jax.tree.map(lambda want: _read(want, want.dtype), asked))))
    for layer, on in where.items():
        for name, leaf in layers[f"layers_{layer}"].items():
            expected = NamedSharding(saved, P("fsdp")) if on is None else on
            assert leaf.sharding.is_equivalent_to(expected, leaf.ndim), (layer, name, leaf.sharding)
            np.testing.assert_array_equal(np.asarray(leaf), bank[name][layer])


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
