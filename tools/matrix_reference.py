#!/usr/bin/env python3
"""The recordings tests/recurrence_matrix.py holds a cell to where no GPU tier's upstream runs (a CPU lane's
interpreted cells, a TPU's): an upstream's own computation on a CUDA GPU over the cell's draws, which are host
NumPy's and the test draws again (`recurrence_matrix._inputs`), Dew's float64 token recurrence on the GPU the
truth, recorded as a summary (`record_case(..., summary=True)`): fla's own layer
(tests/delta_rule_support.py's `FLA_LAYER_SIDE`, a draw a request, served by `--serve`), sized paired with
the cell's own kernel; or mamba_ssm's scan (`recurrence_matrix.UPSTREAMS`, `ssd_support.mamba_side`, a block
of draws a call), sized on the recording alone where the cell's kernel is a TPU's, which no GPU runs (row
12126).

    PYTHONPATH=src:tests:tools python tools/matrix_reference.py [--add] <upstream> <python> <case>...

`<upstream>` `fla` or `mamba_ssm`, each case its axis values joined by `-`
(`recurrence_matrix._on_par_recorded`'s site), on a GPU, `<python>` the upstream's cohort's interpreter
(tools/reference_releases.py, `COHORTS`), serving the tier's release (`recurrence_matrix.tier_release`),
refused otherwise. What lands is the upstream's file (`recurrence_matrix.RECORDED`, `DESTINATIONS`), or past
`fetched_fixtures.IN_GIT` its pin beside the store's copy (tests/fixtures/fetched/), uploaded by
`fetched_fixtures.upload`: the cases named alone, or with `--add` beside the file's other cells as they were
(`kept`), recorded by the same release, each added run's device and cases in its provenance.
"""

import dataclasses
import functools
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

COHORTS = {"fla": "fla", "mamba_ssm": "mamba-ssm"}
"""Each upstream's reference releases (tools/reference_releases.py): the environment its variant runs and
tools/check_tool_types.py checks it in."""

BLOCK = 16
"""The draws a call of mamba_ssm's scan takes at once (`mamba_side`, an interpreter's start a call)."""


def serve(source: str) -> None:
    """The torch side: fla's layer (`FLA_LAYER_SIDE`'s `fla_layer`, its source at `source`) answering each
    request (`delta_rule_support.fla_request`), its startup line fla's release and the device. fla itself
    imported by the layer's source alone, so this tool's other variant's environment needs none
    (`COHORTS`)."""
    from importlib.metadata import version

    import reference_worker
    import torch

    namespace: dict[str, Any] = {"__name__": "fla_layer"}
    exec(Path(source).read_text(), namespace)

    def answer(request):
        return namespace["fla_layer"](request, str(request["form"]), str(request["dtype"]))

    reference_worker.serve(answer, f"{version('fla-core')} {torch.cuda.get_device_name()}")


def recorded(answered, label: str) -> dict:
    """The cell `label`'s summary recording: `upstream`'s answer on each seed's draw (`answered(named,
    starts)`'s function of a draw's inputs, `fla_answers` or `mamba_answers`) and Dew's float64 token
    recurrence the truth, its count sized paired with the cell's kernel where a GPU runs it, else on the
    recording alone (a TPU's cell)."""
    import jax
    import numpy as np
    import recurrence_matrix as matrix
    from kernel_matrix import AXES
    from recorded_references import record_case
    from reference_error import widened, with_gradients
    from test_recurrence_chunk import token_by_token

    named = dict(zip(AXES["recurrence"], label.split("-"), strict=True))
    hooks, starts = matrix.FORMS[named["form"]], matrix._starts(named)
    exact = jax.jit(with_gradients(lambda operands: matrix._wide(token_by_token(
        hooks, dataclasses.replace(operands, starts=starts)))))
    answer = answered(named, starts)

    def evaluate(inputs):
        with jax.enable_x64(new_val=True):
            truth = matrix._leaves(exact(*widened(matrix._split(named, inputs))))
        return answer(inputs), {name: np.asarray(value, np.float64) for name, value in truth.items()}

    dew = (None if named["kernel"] == "tpu"
           else functools.partial(dew_leaves, named, jax.jit(matrix._step(named, named["kernel"]))))
    return record_case(label, answer.draw if hasattr(answer, "draw") else functools.partial(
        matrix._inputs, named), evaluate, store_inputs=False, summary=True, dew=dew)


def dew_leaves(named: dict, step, inputs: dict) -> dict:
    """Dew's own cell `named`'s `step` on a recording's draw `inputs`, its leaves host arrays: what the
    recording's count is sized paired with (`record_case`'s `dew`)."""
    import numpy as np
    import recurrence_matrix as matrix

    leaves = matrix._leaves(step(*matrix._split(named, inputs)))
    return {name: np.asarray(value) for name, value in leaves.items()}


def fla_answers(worker):
    """fla's layer through `worker` (`serve`), a draw a request: `recorded`'s `answered`."""
    import recurrence_matrix as matrix
    from delta_rule_support import fla_request

    def answered(named, starts):
        hooks = matrix.FORMS[named["form"]]
        epsilon = 0.0 if hooks.output is None else hooks.output.epsilon

        def answer(inputs):
            operands = {name: value[None] for name, value in inputs.items()
                        if name not in ("d_out", "d_final")}
            found = worker.ask(fla_request(matrix.FLA_LAYERS[named["form"]], operands,
                                           (inputs["d_out"][None], inputs["d_final"][None]), starts,
                                           named["dtype"], epsilon=epsilon))
            return {name: value[0] for name, value in found.items()}

        return answer

    return answered


def mamba_answers(named: dict, starts):
    """mamba_ssm's scan on a cell's draws (`recurrence_matrix.UPSTREAMS`) as `recorded`'s answer of a cell:
    the live cells' block arm (`upstream_support.UpstreamBlocks`), `BLOCK` draws a call from the draw asked,
    one block's answers held at a time, its `draw` the cell's own (`recurrence_matrix._inputs`)."""
    import recurrence_matrix as matrix
    from upstream_support import UpstreamBlocks

    def run_block(drawn: list) -> list:
        # A recording's draw is its cell's inputs, the cotangents among them (`recurrence_matrix._inputs`).
        inputs = [each for (each,) in drawn]
        return matrix.upstream_block(
            named, starts, [{name: value for name, value in each.items() if name not in ("d_out", "d_final")}
                            for each in inputs], [(each["d_out"], each["d_final"]) for each in inputs])

    return BlockAnswers(UpstreamBlocks(run_block, lambda seed: (matrix._inputs(named, seed),), BLOCK,
                                       bounded=True))


def with_truth(answer, exact):
    """`record_case`'s `evaluate` of a recording's upstream answer: `answer(inputs)` beside the float64 truth,
    `exact` (a program of a draw's inputs, its leaves by name) run on the inputs widened under x64."""
    import jax
    import numpy as np
    from reference_error import widened

    def evaluate(inputs):
        with jax.enable_x64(new_val=True):
            truth = exact(widened(inputs))
        return answer(inputs), {leaf: np.asarray(value, np.float64) for leaf, value in truth.items()}

    return evaluate


@dataclasses.dataclass(frozen=True)
class BlockAnswers:
    """`recorded`'s answer through an upstream's block arm (`upstream_support.UpstreamBlocks`) whose draws
    are a cell's inputs: `draw(seed)` the cell's draw, kept for its block's start, and a draw's answer."""

    blocks: Any

    def draw(self, seed: int) -> dict:
        return self.blocks.drawn(seed)[0]

    def __call__(self, inputs: dict) -> dict:
        return self.blocks(inputs)


def kept(path, labels: list[str], version: str) -> tuple[dict, dict | None]:
    """The cells of the recording at `path` but `labels`' (recorded again), each array by name, and its
    provenance (None where no recording is there yet), where the same release recorded them (`version`): a
    run `--add` leads keeps the file's other cells as they were, its provenance naming each added run's
    device and cases (`main`'s `added`); another release's cells would mix two releases in one file."""
    import json

    import numpy as np
    from fetched_fixtures import local

    found = local(path)
    if not found.is_file():
        return {}, None
    with np.load(found, allow_pickle=False) as stored:
        held = dict(stored)
    was = json.loads(str(held.pop("provenance")))
    if was["revision"] != version:
        raise SystemExit(f"{path} holds {was['revision']}, this run {version}: record every cell again, "
                         "without --add")
    return {name: value for name, value in held.items() if name.split(".", 1)[0] not in labels}, was


def main() -> None:
    """`--serve <source>`: fla's torch side. Else the recording of each named cell of the upstream named,
    saved as its fixture (`recurrence_matrix.RECORDED`), beside its other cells where `--add` leads."""
    if sys.argv[1] == "--serve":
        serve(sys.argv[2])
        return
    import os

    from delta_rule_support import FLA_LAYER_SIDE
    from fetched_fixtures import save
    from recorded_references import provenance
    from recurrence_matrix import RECORDED, tier_release
    from reference_worker import session
    from ssd_support import mamba_release

    adding = sys.argv[1] == "--add"
    upstream, python, *labels = sys.argv[1 + adding:]
    stored = {}
    if upstream == "fla":
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "fla_layer.py"
            source.write_text(FLA_LAYER_SIDE)
            with session([python, __file__, "--serve", str(source)]) as worker:
                version, device = worker.started.split(maxsplit=1)
                # The release a replay holds the recording to, checked before any GPU time is spent.
                if version != tier_release(upstream):
                    raise SystemExit(f"{python} serves fla-core {version}; the tier's reference is "
                                     f"{tier_release(upstream)}")
                for label in labels:
                    began = time.perf_counter()
                    stored.update(recorded(fla_answers(worker), label))
                    print(f"{label}: recorded in {time.perf_counter() - began:.0f} s", flush=True)
        reference, license = f"fla-core-{version}", "MIT"
    elif upstream == "mamba_ssm":
        os.environ["DEW_MAMBA_PYTHON"] = python
        version, device = mamba_release(python)
        # The release a replay holds the recording to, checked before any GPU time is spent.
        if version != tier_release(upstream):
            raise SystemExit(f"{python} serves mamba_ssm {version}; the tier's reference is "
                             f"{tier_release(upstream)}")
        for label in labels:
            began = time.perf_counter()
            stored.update(recorded(mamba_answers, label))
            print(f"{label}: recorded in {time.perf_counter() - began:.0f} s", flush=True)
        reference, license = f"mamba_ssm {version}", "Apache-2.0"
    else:
        raise SystemExit(f"an upstream {sorted(COHORTS)} names, not {upstream!r}")
    device = device.strip()
    details: dict[str, object] = {"truth": "Dew's token recurrence in float64 on the GPU"}
    if adding:
        held, was = kept(RECORDED[upstream], labels, version)
        stored = held | stored
        if was is not None:
            # The file's own device stays its provenance's; each added run's device and cases beside it.
            details["added"] = [*was.get("added", []), {"device": device, "cases": labels}]
            device = was["device"]
    flag = "--add " if adding else ""
    stored["provenance"] = provenance(
        upstream, version, device,
        f"PYTHONPATH=src:tests:tools python tools/matrix_reference.py {flag}{upstream} <python> <case>...",
        **details)
    written = save(RECORDED[upstream], stored, reference=reference,
                   license=license)
    print(f"wrote {written}", flush=True)


if __name__ == "__main__":
    main()
