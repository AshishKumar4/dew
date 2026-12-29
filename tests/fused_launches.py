"""Writes fused_launches.json (`kernel_compile.FUSED`): what each model flow's Dew programs launch fused with
their products (`kernel_compile.fused_products`) on every GPU generation Dew compiles for
(`kernel_compile.gate_generations`), each variant's flows (`Flow.lane`) compiled for a GPU by what its tier's
prepare compiles them by (`model_flows._compiled`), a process a variant and generation; and what the frontier
step does (`test_frontier_composition.sm103_step`):

    python tests/fused_launches.py > tests/fused_launches.json

A program its prepare leaves to its GPU (a convolution's, whose algorithm only its GPU picks) is compiled here
offline, and what its GPU compiles is held to that as it runs (`model_flows.loaded`). A release of Rime or JAX
that fuses more into a launch, or a flow's change, writes the table anew; one that fuses less is what
`kernel_compile.held_fusions` is for. Run it where cuDNN is installed, which some generations' attention loads
as it compiles, each process seeing none of the host's GPUs, for which cuDNN would take its kernels."""

import json
import os
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lane_environment
import tier_wire
from kernel_compile import gate_generations
from process_support import fresh, fresh_environment

TOPOLOGY = """import sys
from pathlib import Path
from generation_support import node_topology
print(len(node_topology(Path(sys.argv[1]), gpu=sys.argv[2]).read_bytes()))
"""

FLOWS = """import json
import os
import dew  # before jaxlib loads, so XLA_FLAGS' flags are proven held
import model_flows
import tier_wire
from generation_support import node_target
from kernel_compile import fused_products
from dew.training.ahead import compile_programs, host_gpus
found, target, topology = {}, node_target(), os.environ[tier_wire.TOPOLOGY]

def launched(flow, named, kind):
    name, (compiled, *_) = f"{kind} dew", model_flows._compiled(flow, named, "dew", target, kind)
    if compiled is None:
        compiled = compile_programs({name: named[name]}, target.generation, target.multiprocessors,
                                    topology=topology, memory_only=True)
    return fused_products(compiled.programs[name].loaded(host_gpus(target.generation, topology, 1)))

for flow in model_flows.FLOWS:
    if flow.lane != model_flows.users_process():
        model_flows.held_process(flow)
        named = model_flows.programs_of(flow)
        found[flow.name] = {kind: launched(flow, named, kind) for kind in flow.kinds}
print(json.dumps(found))
"""

FRONTIER = """import json
from kernel_compile import fused_products
from test_frontier_composition import sm103_step
print(json.dumps({"the frontier step": {"train": fused_products(sm103_step()[0].executable)}}))
"""


def _process(script: str, **variables: str) -> dict:
    """What `script` prints, run as the suite configures a process of the lane's on a host of no GPU."""
    return fresh(script, variables=lane_environment.configured({
        **os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": fresh_environment()["PYTHONPATH"], **variables}))


def fused_on(gpu: str, users: bool, directory: Path) -> dict:
    """The flows of a variant, a user's process's or the lane's, each kind's fused launches on a `gpu`."""
    topology = directory / f"{gpu}-{users}"
    fresh(TOPOLOGY, str(topology), gpu, platforms="cpu")
    return _process(FLOWS, **{tier_wire.PREPARE: "1", tier_wire.TOPOLOGY: str(topology),
                              lane_environment.USERS_ARITHMETIC: str(int(users))})


def frontier() -> dict:
    """The frontier step's fused launches, as a flow's (`fused_on`)."""
    return _process(FRONTIER)


def table(cells: Iterable[tuple[str, dict]]) -> dict:
    """`kernel_compile.FUSED`'s contents, of each generation's flows (`fused_on`)."""
    found: dict = {}
    for gpu, flows in cells:
        for flow, kinds in flows.items():
            for kind, launches in kinds.items():
                stated = found.setdefault(flow, {}).setdefault(kind, {"on": [], "fused": {}})
                stated["on"].append(gpu)
                for site, fused in launches.items():
                    for arrays, count in fused.items():
                        stated["fused"].setdefault(site, {}).setdefault(arrays, {})[gpu] = count
    return found


def main() -> None:
    variants = [(gpu, users) for users in (False, True) for gpu in gate_generations()]
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
        flows = pool.map(lambda each: (each[0], fused_on(*each, Path(directory))), variants)
        cells = [*flows, ("sm103", frontier())]
    print(json.dumps(table(cells), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
