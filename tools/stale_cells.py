"""The GEMM cells this GPU's build would route by receipts timed against another build
(`dew.nn.kernels.grouped_cells.stale`): the native-stack candidate's GPU qualification runs it on each
supported GPU generation with the candidate's wheels installed, before the stack is promoted, so a faster
cuBLAS re-times the cells it may have turned rather than leaving their verdicts standing. Each flagged cell
keeps routing as it does until its re-timed receipt replaces it.

    python tools/stale_cells.py

It reports the GPU it ran on (its generation and compute capability), the jaxlib and the cuBLAS it loaded,
and each flagged cell by its generation, product, its own matrix and launch form (`flagged`: a launch of
products together by its matrices), rows and the build it was timed against, a
generation's kind-wide receipt (`grouped_cells.BEHIND`, which records no build) and the other GEMM products'
declared cells (`grouped_cells.unstamped`: NVFP4, blockwise FP8, the A100's grouped forward) among them;
exit 0 where none of the generation's cells is stale, 1 where some are, and 2 where it cannot judge: no
GPU, no cuBLAS, or a generation no receipt timed (untested, not clear).
"""

import sys

import jax

from dew.nn.kernels import generation, grouped_cells


def flagged(build: grouped_cells.Reference, gpu: str) -> list[tuple]:
    """`gpu`'s cells stale at `build` (`grouped_cells.stale`), each as the report names it: its product, its
    launch form and its cell (a timing's own matrix, `Timing.matrix`, beside its receipt's other matrices;
    a launch of products together's matrices), its rows and the build it was timed against."""
    cells = []
    for receipt in grouped_cells.stale(build):
        if receipt.generation != gpu:
            continue
        rows = receipt.timed
        if isinstance(receipt, grouped_cells.Together):
            form, cell = "together", tuple(sorted(rows.matrices))
        else:
            forms = (("grouped", not receipt.dense), ("formed", receipt.formed),
                     ("epilogued", receipt.epilogued))
            form = " ".join(name for name, held in forms if held) or "plain"
            cell = receipt.matrix
        cells.append((receipt.made.value, form, cell, (rows.fewest, rows.most), receipt.reference))
    return cells


def main() -> int:
    # The GPU first: a host with none asks no CUDA plugin for its cuBLAS.
    gpus = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpus:
        print("no GPU here: untested")
        return 2
    try:
        build = grouped_cells.installed()
    except (RuntimeError, SystemError) as refused:
        # An installed CUDA plugin whose cuBLAS does not load: its native version reader raises (JAX's
        # CublasGetVersion; an untranslated SystemError, as dew._cache records) where JAX enumerated the GPU
        # unchecked (JAX_SKIP_CUDA_CONSTRAINTS_CHECK).
        print(f"no cuBLAS version readable ({refused}): untested")
        return 2
    if build.cublas is None:
        print(f"no cuBLAS loaded (jaxlib {build.jaxlib}): untested")
        return 2
    gpu = generation.device_generation()
    print(f"{gpus[0].device_kind}: {gpu}, compute capability {gpus[0].compute_capability}; jaxlib "
          f"{build.jaxlib}, cuBLAS {build.cublas}")
    timed = [receipt for receipt in (*grouped_cells.timings(), *grouped_cells.TOGETHER)
             if receipt.generation == gpu]
    kind_wide = gpu in grouped_cells.BEHIND
    others = [(product, cell) for generation, product, cell in grouped_cells.unstamped() if generation == gpu]
    if not timed and not kind_wide and not others:
        print(f"no receipt times {gpu}'s cells: untested")
        return 2
    cells = flagged(build, gpu)
    for made, form, cell, (fewest, most), reference in cells:
        print(f"stale: {gpu} {made} {form} {cell} at {fewest}-{most} rows, "
              f"timed against {reference or 'an unrecorded build'}")
    if kind_wide:
        print(f"stale: {gpu} every dense kind (forward, input and kernel gradient), timed kind-wide against "
              "an unrecorded build")
    for product, cell in others:
        print(f"stale: {gpu} {product} {cell}, timed against an unrecorded build")
    stale = len(cells) + kind_wide + len(others)
    print(f"{stale} of {gpu}'s {len(timed) + kind_wide + len(others)} cells timed against another build than "
          f"{build}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
