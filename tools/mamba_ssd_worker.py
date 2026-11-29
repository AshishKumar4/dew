"""mamba_ssm's own `mamba_chunk_scan_combined` over blocks of draws of Dew's rated scan: the worker of
tests/ssd_support.py's `mamba_side` (its protocol tools/reference_worker.py, frames), run in the
interpreter `DEW_MAMBA_PYTHON` names, one process a test process, so mamba_ssm's autotuned kernels tune
once.

    python tools/mamba_ssd_worker.py    frames on stdin, each answered

A request holds Dew's leaves by name stacked on a leading draw axis `[N, B, S, ...]`
(`recurrence_chunk.chunk`'s names: the values `x`, the keys `B`, the queries `C`, the write gate the step
`dt`, the rate `A`, the skip `D` and the memory, keys by values, mamba_ssm's transposed), `leaves` and
`dtypes` comma-joined (each leaf run in its own dtype), the cotangents of the output and final memory
(`d_out`, `d_final`), the chunk (`chunk`), and a row's documents as mamba_ssm's `seq_idx` (`seq`) where its
rows hold several. Its answer: the output, the final memory and every leaf's gradient (`out`, `final`,
`d_<leaf>`), stacked. The draws run as one call, each draw's heads and groups its own of the call's, its rate
and skip per head.
"""

import sys
import time
from importlib.metadata import version

import numpy as np
import torch
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from reference_worker import serve

COHORT = "mamba-ssm"
"""The reference releases this tool runs against (tools/reference_releases.py)."""


def answer(given: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """mamba_ssm's scan and its gradients on a request's draws (`scanned`), host arrays, its every CUDA tensor
    out of scope before the cached blocks are given back, so the test process's GPU work after the answer
    has them."""
    found = scanned(given)
    torch.cuda.empty_cache()
    return found


def scanned(given: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The scan's outputs and every leaf's gradient as host arrays, its timing a line on stderr."""
    begun = time.perf_counter()
    leaves = str(given["leaves"]).split(",")
    kinds = dict(zip(leaves, str(given["dtypes"]).split(","), strict=True))
    chunk = int(given["chunk"])
    seq = torch.from_numpy(given["seq"]).to("cuda", torch.int32) if "seq" in given else None
    held = {name: torch.from_numpy(given[name]).to("cuda", getattr(torch, kinds[name])).requires_grad_()
            for name in leaves}
    draws, rows, length = held["value"].shape[:3]

    def fold(x):
        # [N, B, S, H, ...] to one call's rows, each draw's heads (groups) its own: [B, S, N H, ...].
        x = x.movedim(0, 2)
        return x.reshape(rows, length, -1, *x.shape[4:])

    state = held["state"].movedim(0, 1).reshape(rows, -1, *held["state"].shape[-2:]).transpose(-1, -2)
    torch.cuda.synchronize()
    staged = time.perf_counter()
    y, final = mamba_chunk_scan_combined(
        fold(held["value"]), fold(held["beta"]), held["rate"].reshape(-1), fold(held["key"]),
        fold(held["query"]), chunk, D=held["skip"].reshape(-1), initial_states=state, seq_idx=seq,
        return_final_states=True)
    y = y.reshape(rows, length, draws, -1, *y.shape[3:]).movedim(2, 0)
    final = final.transpose(-1, -2).reshape(rows, draws, -1, *final.shape[-2:][::-1]).movedim(1, 0)
    d_out, d_final = (torch.from_numpy(given[name]).to("cuda", torch.float32)
                      for name in ("d_out", "d_final"))
    torch.autograd.backward((y.float(), final.float()), (d_out, d_final))
    torch.cuda.synchronize()
    ran = time.perf_counter()
    found = {"out": y, "final": final, **{f"d_{name}": held[name].grad for name in leaves}}
    answered = {name: value.detach().float().cpu().numpy() for name, value in found.items()}
    print(f"K mamba_ssm {draws} draws: staged {staged - begun:.2f} s, kernels {ran - staged:.2f} s, "
          f"back {time.perf_counter() - ran:.2f} s", file=sys.stderr, flush=True)
    return answered


if __name__ == "__main__":
    serve(answer, f"mamba_ssm-{version('mamba_ssm')} {torch.cuda.get_device_name()}", frames=True)
