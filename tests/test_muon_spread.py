"""Muon's spread Newton-Schulz (`dew.newton_schulz._spread_orthogonalized`): over a pool of two hosts each
replica's matrices stay on that replica, so the update moves none between the hosts; over an expert-parallel
mesh each expert bank iterates where it lies and the matrices every device holds whole gather once; and every
matrix comes out as it does on one device."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

RANK = r"""
import json, os
import jax, numpy as np, optax
jax.distributed.initialize(os.environ["JAX_COORDINATOR_ADDRESS"], int(os.environ["DEW_PROCESS_COUNT"]),
                           int(os.environ["DEW_PROCESS_ID"]))
from jax.sharding import NamedSharding, PartitionSpec as P
from dew.newton_schulz import NEWTON_SCHULZ, orthogonalized, spread_on
from dew.telemetry.instrumentation import hlo_flops, hlo_instructions
from dew.telemetry.trace import collective
from dew.training import MeshSpec

mesh = MeshSpec(fsdp=8, replicas=2).build(jax.devices())
def check(layout):
    rng = np.random.default_rng(0)
    if layout == "stacks":
        # Two stacks of 14 matrices, split between the replicas by their first axis, a direct call's.
        numbers = {name: optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
                   for name in ("a", "b")}
        values = {name: rng.standard_normal((14, 64, 128)).astype(np.float32) for name in ("a", "b")}
        laid = NamedSharding(mesh, P("data", "fsdp", None))
    else:
        # 28 layers' own matrices, their rows split across each replica's devices (`layers`), every replica
        # holding them alike, or across the replicas (`rows`).
        names = [f"layer{index:02d}" for index in range(28)]
        numbers = dict.fromkeys(names, optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1))
        values = {name: rng.standard_normal((64, 128)).astype(np.float32) for name in names}
        laid = NamedSharding(mesh, P("data" if layout == "rows" else "fsdp", None))
    updates = {name: jax.make_array_from_callback(value.shape, laid, lambda index, value=value: value[index])
               for name, value in values.items()}
    coeffs = np.asarray(NEWTON_SCHULZ)

    def spread(updates):
        return orthogonalized(updates, numbers, coeffs, 5, 1e-8)

    placement = dict.fromkeys(values, laid)
    with jax.set_mesh(mesh), spread_on(placement if layout != "stacks" else None):
        step = jax.jit(spread, out_shardings=placement)
        compiled = step.lower(updates).compile()
        done = compiled(updates)
    with jax.set_mesh(mesh):
        unplaced = jax.jit(spread, out_shardings=placement).lower(updates).compile()
    products = [flops.hardware if (flops := hlo_flops(each)) is not None and not flops.unsized else None
                for each in (compiled, unplaced)]
    found = {name: instruction.groups for name, instruction in hlo_instructions(compiled).items()
             if collective(instruction.op) is not None and not instruction.op.endswith("-done")}
    process_of = [device.process_index for device in np.asarray(mesh.devices).reshape(-1)]
    crossing = sorted(name for name, groups in found.items()
                      if not groups or any(len({process_of[each] for each in group}) > 1 for group in groups))
    with jax.default_device(jax.local_devices()[0]):
        whole = {name: np.asarray(value)
                 for name, value in jax.jit(lambda update: orthogonalized(update, numbers, coeffs, 5, 1e-8))(
                     values).items()}
    equal = all(np.array_equal(np.asarray(shard.data).view(np.uint32),
                               whole[name][shard.index].view(np.uint32))
                for name, value in done.items() for shard in value.addressable_shards)
    print("SPREAD " + json.dumps({"rank": jax.process_index(), "layout": layout, "collectives": len(found),
                                  "crossing": crossing[:6], "equal": equal, "products": products}),
          flush=True)

for layout in ("stacks", "layers", "rows"):
    check(layout)
"""


def test_a_two_host_pools_muon_update_moves_no_matrix_between_its_hosts_and_is_one_devices(tmp_path):
    """Exercise layer, stacked and row placements on the same two ranks, checking every updated
    shard against one device's result and the collective groups against the host boundary."""
    script = tmp_path / "rank.py"
    script.write_text(RANK)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
           "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", "dew._cli.main", "launch", "--processes-per-host", "2",
                           "--env", "JAX_PLATFORMS=cpu", "--",
                           sys.executable, str(script)],
                          env=env, capture_output=True, text=True, timeout=900)
    said = [json.loads(line.partition("SPREAD ")[2])
            for line in done.stdout.splitlines() if "SPREAD " in line]
    expected = {(name, rank) for name in ("stacks", "layers", "rows") for rank in range(2)}
    assert done.returncode == 0 and {(r["layout"], r["rank"]) for r in said} == expected, (
        (done.stdout + done.stderr)[-4000:])
    assert all(found["equal"] and found["collectives"] for found in said), said
    for found in said:
        layout = found["layout"]
        spread, unplaced = found["products"]
        assert spread and unplaced, found
        if layout == "layers":
            # Each host repeats the same stack, so every device has twice the work.
            assert not found["crossing"] and spread == 2 * unplaced, found
        else:
            # Only a matrix whose rows span hosts must cross between them.
            assert spread == unplaced and bool(found["crossing"]) == (layout == "rows"), found


def test_a_replica_axis_crosses_the_slow_network_only_between_hosts():
    """Two GPU processes on one host still share links. CPU processes stand for separate hosts."""
    from types import SimpleNamespace

    import numpy as np

    from dew.distributed.placement import crosses_granules

    def mesh(*devices):
        return SimpleNamespace(devices=np.asarray(devices, dtype=object).reshape(2, 1),
                               axis_names=("data", "fsdp"))

    def gpu(process: int, host: int):
        return SimpleNamespace(platform="gpu", process_index=process, slice_index=host)

    assert not crosses_granules(mesh(gpu(0, 0), gpu(1, 0)), ("data",))
    assert crosses_granules(mesh(gpu(0, 0), gpu(1, 1)), ("data",))
    assert crosses_granules(mesh(*(SimpleNamespace(platform="cpu", process_index=index) for index in (0, 1))),
                            ("data",))
    assert not crosses_granules(mesh(gpu(0, 0), gpu(1, 1)), ("fsdp",))


@pytest.mark.mesh(devices=8)
def test_a_hosts_replicas_spread_the_matrices_each_holds_alike_over_every_device():
    """On a single host each device gets a matrix. Compare products and every resulting bit."""
    import jax
    import numpy as np
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.newton_schulz import NEWTON_SCHULZ, orthogonalized, spread_on
    from dew.telemetry.instrumentation import hlo_flops
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=4).build(jax.devices()[:8])
    names = [f"layer{index}" for index in range(8)]
    numbers = {name: optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1) for name in names}
    rng = np.random.default_rng(0)
    values = {name: rng.standard_normal((64, 128)).astype(np.float32) for name in names}
    laid = NamedSharding(mesh, P("fsdp", None))
    coeffs = np.asarray(NEWTON_SCHULZ)

    def spread(updates):
        return orthogonalized(updates, numbers, coeffs, 5, 1e-8)

    def products(compiled) -> float:
        # Each product counted once, every one sized (`hlo_flops`).
        flops = hlo_flops(compiled)
        assert flops is not None and flops.hardware > 0 and not flops.unsized, flops
        return flops.hardware

    updates = {name: jax.device_put(value, laid) for name, value in values.items()}
    with jax.set_mesh(mesh), spread_on(dict.fromkeys(names, laid)):
        step = jax.jit(spread, out_shardings=dict.fromkeys(names, laid))
        program = step.lower(updates).compile()
        done = program(updates)
        each = products(program)
    alone = jax.jit(spread)
    with jax.default_device(jax.devices()[0]):
        program = alone.lower(values).compile()
        whole = program(values)
        every = products(program)
    assert each * 8 == every
    assert all(np.array_equal(np.asarray(done[name]), np.asarray(whole[name])) for name in names)


def expert_layers(mesh):
    """Three layers' Muon updates on an expert-parallel mesh, by name: their shapes, dimension numbers and
    placement. Each layer's bank of sixteen experts' 64 x 128 matrices is split over the experts' axis; its
    shared expert's one matrix of that shape and its 64 x 64 query projection every device holds whole."""
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P

    bank = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
    plain = optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    leaves = {"experts": ((16, 64, 128), bank, P("expert")), "shared": ((64, 128), plain, P()),
              "query": ((64, 64), plain, P())}
    layers = [f"layer{index}" for index in range(3)]
    shapes, numbers, placement = (
        {layer: {name: leaf[at] for name, leaf in leaves.items()} for layer in layers} for at in range(3))
    return shapes, numbers, {layer: {name: NamedSharding(mesh, spec) for name, spec in specs.items()}
                             for layer, specs in placement.items()}


def test_an_expert_parallel_muon_update_moves_no_bank_and_gathers_the_rest_once():
    """Compiled for eight GPUs over the experts' axis, the update of three layers' expert banks, shared
    experts of the banks' matrix shape and query projections holds no collective-permute and no all-to-all:
    each bank iterates where it lies, and the shared experts and the projections, which every device holds
    whole, each join one stack whose result gathers once; one layer's bank and shared expert join
    nothing."""
    import collections

    import jax
    import numpy as np

    from dew.newton_schulz import NEWTON_SCHULZ, joined_held, orthogonalized, spread_on
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective
    from dew.training import MeshSpec

    mesh = MeshSpec(expert=8).build(compile_only_gpus("sm90", 8, 2**36))
    shapes, numbers, placement = expert_layers(mesh)
    updates = jax.tree.map(lambda shape, sharding: jax.ShapeDtypeStruct(shape, np.float32, sharding=sharding),
                           shapes, placement, is_leaf=lambda node: isinstance(node, tuple))
    coeffs = np.asarray(NEWTON_SCHULZ)
    with jax.set_mesh(mesh), spread_on(placement):
        compiled = jax.jit(lambda update: orthogonalized(update, numbers, coeffs, 5, 1e-8),
                           out_shardings=placement).lower(updates).compile()
    found = collections.Counter(collective(instruction.op)
                                for instruction in hlo_instructions(compiled).values()
                                if not instruction.op.endswith("-done"))
    assert found["collective-permute"] == found["all-to-all"] == 0 and found["all-gather"] <= 2, found
    # A layer's bank and its shared expert iterate apart, so one layer joins nothing a plan could part.
    with jax.set_mesh(mesh), spread_on(placement):
        _, held = joined_held(lambda: jax.make_jaxpr(lambda update: orthogonalized(
            update, {"layer0": numbers["layer0"]}, coeffs, 5, 1e-8))({"layer0": updates["layer0"]}))
    assert held == (), held


def test_on_one_h100_a_bank_iterates_where_it_lies_and_only_the_small_stacks_join():
    """On one H100, a Muon update of two layers' 256-expert banks and two shared experts of their matrix
    shape joins the shared experts into one stack and iterates each bank alone: copying a bank into the join
    costs more than the launches its own iteration adds (`newton_schulz._joins`, the H100's measured stream
    rate and launch seconds), where it copied both banks whole every step."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    from dew.newton_schulz import (
        NEWTON_SCHULZ,
        joined_bytes,
        joined_held,
        ns_operands,
        orthogonalized,
        released,
    )
    from dew.nn.kernels import generation

    bank = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
    plain = optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    shapes = {"bank0": (256, 512, 2048), "bank1": (256, 512, 2048), "shared0": (512, 2048),
              "shared1": (512, 2048)}
    updates = {name: jax.ShapeDtypeStruct(shape, jnp.bfloat16) for name, shape in shapes.items()}
    numbers = {name: bank if len(shape) == 3 else plain for name, shape in shapes.items()}
    def traced(group):
        with generation.assumed("sm90"), released(group):
            return joined_held(lambda: jax.make_jaxpr(lambda update: orthogonalized(
                update, numbers, np.asarray(NEWTON_SCHULZ), 5, 1e-8))(updates))[1]

    shared = [jax.ShapeDtypeStruct((1, 512, 2048), jnp.bfloat16)] * 2
    want = joined_bytes(shared, 1, ns_operands(jnp.bfloat16))
    # Priced off the cut the iteration runs at each group (`spread_stacks`, then its kinds): two at a time
    # still join the shared experts, three at a time cut them apart, so nothing joins, whatever group the
    # trace itself ran (a plan resumed at two; row 19914).
    for held in (traced(None), traced(2)):
        (joined,) = held
        assert [joined.held(group) for group in (1, 2, 3, None)] == [0, want, 0, want], held


@pytest.mark.mesh(devices=8)
def test_an_expert_parallel_muon_update_is_one_devices_bit_for_bit():
    """The update `test_an_expert_parallel_muon_update_moves_no_bank_and_gathers_the_rest_once` compiles,
    run on eight devices, holds every matrix as one device's update does, to the bit."""
    import jax
    import numpy as np

    from dew.newton_schulz import NEWTON_SCHULZ, orthogonalized, spread_on
    from dew.training import MeshSpec

    mesh = MeshSpec(expert=8).build(jax.devices()[:8])
    shapes, numbers, placement = expert_layers(mesh)
    rng = np.random.default_rng(0)
    values = jax.tree.map(lambda shape: rng.standard_normal(shape).astype(np.float32), shapes,
                          is_leaf=lambda node: isinstance(node, tuple))
    coeffs = np.asarray(NEWTON_SCHULZ)

    def spread(updates):
        return orthogonalized(updates, numbers, coeffs, 5, 1e-8)

    with jax.set_mesh(mesh), spread_on(placement):
        done = jax.jit(spread, out_shardings=placement)(jax.device_put(values, placement))
    with jax.default_device(jax.devices()[0]):
        whole = jax.jit(spread)(values)
    mismatched = [jax.tree_util.keystr(path) for (path, ours), theirs
                  in zip(jax.tree_util.tree_flatten_with_path(done)[0], jax.tree.leaves(whole), strict=True)
                  if not np.array_equal(np.asarray(ours), np.asarray(theirs))]
    assert not mismatched, mismatched


def test_a_float32_update_spread_over_its_fsdp_devices_moves_its_matrices_in_the_iterations_dtype():
    """Compiled for eight H100s at fsdp 8, a float32 Muon update over stacks the layout splits along a weight
    axis moves its matrices to their devices and back in the bfloat16 its Newton-Schulz iterates in, half
    the float32 bytes: the stacks are cast before they move, which leaves every matrix bitwise as the
    iteration's cast after the move did (`newton_schulz.moved_in`)."""
    import jax
    import numpy as np
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.newton_schulz import NEWTON_SCHULZ, ns_operands, orthogonalized, spread_on
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=8).build(compile_only_gpus("sm90", 8, 2**36))
    plain = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
    leaves = {"rows": ((12, 512, 2048), P(None, "fsdp")), "columns": ((12, 2048, 512), P(None, None, "fsdp")),
              "odd": ((5, 256, 256), P(None, "fsdp"))}
    placement = {name: NamedSharding(mesh, spec) for name, (_, spec) in leaves.items()}
    updates = {name: jax.ShapeDtypeStruct(shape, np.float32, sharding=placement[name])
               for name, (shape, _) in leaves.items()}
    assert ns_operands(np.float32) == np.dtype(jax.numpy.bfloat16)
    with jax.set_mesh(mesh), spread_on(placement):
        compiled = jax.jit(lambda update: orthogonalized(update, dict.fromkeys(leaves, plain),
                                                         np.asarray(NEWTON_SCHULZ), 5, 1e-8),
                           out_shardings=placement).lower(updates).compile()
    moved = [instruction for instruction in hlo_instructions(compiled).values()
             if collective(instruction.op) == "all-to-all" and not instruction.op.endswith("-done")]
    assert moved and {instruction.element for instruction in moved} == {"bf16"}, moved
