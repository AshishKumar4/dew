"""Muon's spread Newton-Schulz over a pool of two hosts (`dew.newton_schulz._spread_orthogonalized`): each
replica's matrices stay on that replica, so the update moves none between the hosts, and every matrix comes
out as it does on one device."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

RANK = r"""
import json, os, sys
import jax, numpy as np, optax
jax.distributed.initialize(os.environ["JAX_COORDINATOR_ADDRESS"], int(os.environ["DEW_PROCESS_COUNT"]),
                           int(os.environ["DEW_PROCESS_ID"]))
from jax.sharding import NamedSharding, PartitionSpec as P
from optax.contrib import _muon
from dew.newton_schulz import orthogonalized, spread_on
from dew.telemetry.instrumentation import hlo_flops, hlo_instructions
from dew.telemetry.trace import collective
from dew.training import MeshSpec

mesh = MeshSpec(fsdp=8, replicas=2).build(jax.devices())
rng = np.random.default_rng(0)
layout = os.environ["SPREAD_LAYOUT"]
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
    numbers = {name: optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1) for name in names}
    values = {name: rng.standard_normal((64, 128)).astype(np.float32) for name in names}
    laid = NamedSharding(mesh, P("data" if layout == "rows" else "fsdp", None))
updates = {name: jax.make_array_from_callback(value.shape, laid, lambda index, value=value: value[index])
           for name, value in values.items()}
coeffs = np.asarray(_muon._DEFAULT_NS_COEFFS)


def spread(updates):
    return orthogonalized(updates, numbers, coeffs, 5, 1e-8)


placement = dict.fromkeys(values, laid)
# The updates spread as the commit spreads them (`spread_on`, over where they lie), the stacks by a direct
# call outside it; and the same program spread as no placement tells, each device's products in both.
with jax.set_mesh(mesh), spread_on(placement if layout != "stacks" else None):
    step = jax.jit(spread, out_shardings=placement)
    compiled = step.lower(updates).compile()
    done = step(updates)
with jax.set_mesh(mesh):
    unplaced = jax.jit(spread, out_shardings=placement).lower(updates).compile()
products = [flops.hardware if (flops := hlo_flops(each)) is not None and not flops.unsized else None
            for each in (compiled, unplaced)]
# Every collective's device groups as the compiled module states them (`hlo_instructions`: positions in its
# device assignment, the mesh's devices in order; none where every device takes part), an async pair once.
found = {name: instruction.groups for name, instruction in hlo_instructions(compiled).items()
         if collective(instruction.op) is not None and not instruction.op.endswith("-done")}
process_of = [device.process_index for device in np.asarray(mesh.devices).reshape(-1)]
crossing = sorted(name for name, groups in found.items()
                  if not groups or any(len({process_of[each] for each in group}) > 1 for group in groups))
with jax.default_device(jax.local_devices()[0]):
    whole = {name: np.asarray(value)
             for name, value in jax.jit(lambda update: orthogonalized(update, numbers, coeffs, 5, 1e-8))(
                 values).items()}
# Every shard this process holds, bit for bit as one device's iteration's slice of it.
equal = all(np.array_equal(np.asarray(shard.data).view(np.uint32), whole[name][shard.index].view(np.uint32))
            for name, value in done.items() for shard in value.addressable_shards)
print("SPREAD " + json.dumps({"rank": jax.process_index(), "collectives": len(found),
                              "crossing": crossing[:6], "equal": equal, "products": products}), flush=True)
"""


@pytest.mark.parametrize("layout", ["stacks", "layers", "rows"])
def test_a_two_host_pools_muon_update_moves_no_matrix_between_its_hosts_and_is_one_devices(tmp_path, layout):
    """Muon's update over data 2 x fsdp 8 on two processes of 8 CPU devices, its matrices laid as a two-host
    pool's parameters lie, their rows across each host's devices (`fsdp`): two stacks of 14 matrices each,
    split between the hosts' replicas (`data`) by their first axis, or 28 layers' own matrices, which every
    replica holds alike. The update's program moves the matrices within each process alone, no collective's
    groups spanning both (where the stacks' join of all 28, padded to 32, was replicated on all 16 devices of
    both, and the polynomial's map over the batch gathered its Gram products across them; and the layers'
    were spread over all 16, exchanging each device's share between the hosts, row 15427), and each matrix
    comes out bit for bit as one device's iteration of it."""
    script = tmp_path / "rank.py"
    script.write_text(RANK)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
           "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", "dew._cli.main", "launch", "--processes-per-host", "2",
                           "--env", "JAX_PLATFORMS=cpu", "--env", f"SPREAD_LAYOUT={layout}", "--",
                           sys.executable, str(script)],
                          env=env, capture_output=True, text=True, timeout=900)
    said = [json.loads(line.partition("SPREAD ")[2])
            for line in done.stdout.splitlines() if "SPREAD " in line]
    assert done.returncode == 0 and sorted(found["rank"] for found in said) == [0, 1], (
        (done.stdout + done.stderr)[-4000:])
    # Every shard bit for bit as one device's iteration, each process reading its own program and shards.
    assert all(found["equal"] and found["collectives"] for found in said), said
    for found in said:
        spread, unplaced = found["products"]
        assert spread and unplaced, found
        if layout == "layers":
            # Held alike by each host's replica, iterated within it: no collective spans both hosts, and
            # each device iterates twice the matrices a spread over all sixteen gives it (28 of 32 lanes
            # over 8 against over 16).
            assert not found["crossing"] and spread == 2 * unplaced, found
        else:
            # Split over the replicas (stacks by a direct call, rows by where they lie): spread as no
            # placement tells, the stacks within each replica, the rows over every device.
            assert spread == unplaced and bool(found["crossing"]) == (layout == "rows"), found


def test_a_replica_axis_crosses_the_slow_network_only_between_hosts():
    """Which replica axes Muon iterates within each replica (`spread_on`, `crosses_granules`): GPU ranks on
    one host share its slice and its links, however many processes they are, so their data axis crosses
    nothing; GPUs on two hosts' slices cross; CPU processes stand for hosts; an axis within each process
    crosses nothing. Devices stand in by the fields the rule reads."""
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
    """Eight layers' own matrices held alike by the replicas of one host (data 2 x fsdp 4 on one process's 8
    devices, `spread_on`): the update spreads them over every device, a matrix each, its program's products
    a device an eighth of one device's iteration of them all (the replicas' links share the host, where an
    exchange between them is the cheaper; row 15427), and each matrix comes out bit for bit as there."""
    import jax
    import numpy as np
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from optax.contrib import _muon

    from dew.newton_schulz import orthogonalized, spread_on
    from dew.telemetry.instrumentation import hlo_flops
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=4).build(jax.devices()[:8])
    names = [f"layer{index}" for index in range(8)]
    numbers = {name: optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1) for name in names}
    rng = np.random.default_rng(0)
    values = {name: rng.standard_normal((64, 128)).astype(np.float32) for name in names}
    laid = NamedSharding(mesh, P("fsdp", None))
    coeffs = np.asarray(_muon._DEFAULT_NS_COEFFS)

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
        done = step(updates)
        each = products(step.lower(updates).compile())
    alone = jax.jit(spread)
    with jax.default_device(jax.devices()[0]):
        whole = alone(values)
        every = products(alone.lower(values).compile())
    assert each * 8 == every
    assert all(np.array_equal(np.asarray(done[name]), np.asarray(whole[name])) for name in names)
