"""Muon's spread Newton-Schulz over a pool of two hosts (`dew.newton_schulz._spread_orthogonalized`): each
replica's matrices stay on that replica, so the update moves none between the hosts, and every matrix comes
out as it does on one device."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

RANK = r"""
import json, os, re, sys
import jax, numpy as np, optax
jax.distributed.initialize(os.environ["JAX_COORDINATOR_ADDRESS"], int(os.environ["DEW_PROCESS_COUNT"]),
                           int(os.environ["DEW_PROCESS_ID"]))
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding, PartitionSpec as P
from optax.contrib import _muon
from dew.newton_schulz import orthogonalized
from dew.training import MeshSpec

mesh = MeshSpec(fsdp=8, replicas=2).build(jax.devices())
numbers = {name: optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2) for name in ("a", "b")}
rng = np.random.default_rng(0)
values = {name: rng.standard_normal((14, 64, 128)).astype(np.float32) for name in ("a", "b")}
laid = NamedSharding(mesh, P("data", "fsdp", None))
updates = {name: jax.make_array_from_callback(value.shape, laid, lambda index, value=value: value[index])
           for name, value in values.items()}
coeffs = np.asarray(_muon._DEFAULT_NS_COEFFS)


def spread(updates):
    return orthogonalized(updates, numbers, coeffs, 5, 1e-8)


with jax.set_mesh(mesh):
    step = jax.jit(spread, out_shardings={name: laid for name in values})
    text = step.lower(updates).compile().as_text()
    done = step(updates)
# Every collective's devices by group, its replica groups read in each notation XLA writes them: explicit
# lists, iota (`[groups,size]<=[dims]T(perm)`), and the partitioner's mesh axes (`mesh[...] {axes}`).


def expanded(text):
    if text.startswith("{"):
        listed = re.findall(r"\{([\d,]*)\}", text)
        return [[int(each) for each in group.split(",") if each] for group in listed]
    if text.startswith("mesh["):
        sizes = [(name, int(size)) for name, size in re.findall(r"'(\w+)'=(\d+)", text)]
        kept = re.findall(r"'(\w+)'", text.partition("] ")[2])
        ids = np.arange(int(np.prod([size for _, size in sizes]))).reshape([size for _, size in sizes])
        names = [name for name, _ in sizes]
        order = [names.index(name) for name in [*(each for each in names if each not in kept), *kept]]
        moved = ids.transpose(order)
        return moved.reshape(-1, int(np.prod([size for name, size in sizes if name in kept]))).tolist()
    shape, _, rest = text.partition("<=")
    groups, size = (int(each) for each in shape.strip("[]").split(","))
    dims = [int(each) for each in re.match(r"\[([\d,]+)\]", rest).group(1).split(",")]
    perm = re.search(r"T\(([\d,]+)\)", rest)
    ids = np.arange(int(np.prod(dims))).reshape(dims)
    if perm:
        ids = ids.transpose([int(each) for each in perm.group(1).split(",")])
    return ids.reshape(groups, size).tolist()


# An op's kind follows its result's type, a tuple's with spaces in it (an async start's, an all-to-all's).
KINDS = ("all-gather|all-reduce|reduce-scatter|all-to-all|ragged-all-to-all|collective-permute"
         "|collective-broadcast")
collective = re.compile(rf" ({KINDS})(-start)?\(")
found = []
lines = []
for line in text.splitlines():
    line = re.sub(r", (metadata|frontend_attributes|backend_config)=.*", "", line.strip())
    if collective.search(line):
        lines.append(line[:900])
        groups = re.search(r"replica_groups=(mesh\[[^\]]*\] \{[^}]*\}|\{\{[^=]*?\}\}"
                           r"|\[[\d,]+\]<=\[[\d,]+\](?:T\([\d,]+\))?)", line)
        pairs = re.search(r"source_target_pairs=(\{[^=]*?\}\})", line)
        if groups:
            found.append(expanded(groups.group(1)))
        elif pairs:
            found.append([[int(a), int(b)] for a, b in re.findall(r"\{(\d+),(\d+)\}", pairs.group(1))])
        else:
            found.append(line.strip()[:300])
# A logical device's process, as the mesh orders its devices (the program's device assignment).
process_of = [device.process_index for device in np.asarray(mesh.devices).reshape(-1)]
crossing = [line for line, groups in zip(lines, found, strict=True) if not isinstance(groups, list)
            or any(len({process_of[each] for each in group}) > 1 for group in groups)]
mine = {name: np.asarray(multihost_utils.process_allgather(value, tiled=True))
        for name, value in done.items()}
with jax.default_device(jax.local_devices()[0]):
    whole = {name: np.asarray(value)
             for name, value in jax.jit(lambda update: orthogonalized(update, numbers, coeffs, 5, 1e-8))(
                 values).items()}
equal = all(np.array_equal(mine[name], whole[name]) for name in values)
if jax.process_index() == 0:
    print("SPREAD " + json.dumps({"collectives": len(found), "crossing": crossing[:6], "equal": equal}),
          flush=True)
"""


def test_a_two_host_pools_muon_update_moves_no_matrix_between_its_hosts_and_is_one_devices(tmp_path):
    """Muon's update of two stacks of 14 matrices each, laid as a two-host pool's parameters lie (their
    matrices split between the hosts' replicas, `data`, their rows across each host's devices, `fsdp`), over
    data 2 x fsdp 8 on two processes of 8 CPU devices: the update's program moves the matrices within each
    process alone, no collective's groups spanning both (where the join of all 28, padded to 32, was
    replicated on all 16 devices of both, and the polynomial's map over the batch gathered its Gram products
    across them), and each matrix comes out bit for bit as one device's iteration of it."""
    script = tmp_path / "rank.py"
    script.write_text(RANK)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
           "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", "dew._cli.main", "launch", "--processes-per-host", "2",
                           "--env", "JAX_PLATFORMS=cpu", "--", sys.executable, str(script)],
                          env=env, capture_output=True, text=True, timeout=900)
    said = [line.partition("SPREAD ")[2] for line in done.stdout.splitlines() if "SPREAD " in line]
    assert done.returncode == 0 and said, (done.stdout + done.stderr)[-4000:]
    found = json.loads(said[0])
    # The update's matrices move within each replica, from their rows' split to whole matrices a device.
    assert found["collectives"] and not found["crossing"] and found["equal"], found
