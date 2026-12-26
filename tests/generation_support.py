"""Which assumed GPU generations a test may run its kernels under in this process.

`generation.assumed(name)` routes a call as a `name` GPU would. Lowering under it runs anywhere; running
the routed kernels needs a process that can: a CPU interprets any generation's kernels, and a GPU runs its
own generation's and an older one's (Triton's sm80 kernels on an H100), not a newer one's (Mosaic GPU's
Hopper kernels on an A100, which refuse its pre-Hopper pipelines). The Mosaic GPU interpreter itself
runs in a CPU process only: on a GPU host it reads the device and refuses as the compiler does; and
Mosaic GPU's lowering checks a kernel against the process's own device and lowers its copies for it, so
lowering a generation's Mosaic GPU kernels runs on a CPU or on a GPU that copies as it does (`lowers_as`).
"""

import contextlib
import importlib.util
import os
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest
import tier_wire
from flax.linen.dtypes import canonicalize_dtype

from dew._rime import composites
from dew.nn.kernels import gemm, generation, options, targets


def interprets() -> bool:
    """Whether this process's kernels run interpreted as its run runs them: off a GPU, but not in a GPU tier
    part's prepare, which states them as the node's GPU runs them (`here`), so the run reads its arms from
    the store. Read at import off a GPU alone, a prepare on the node's CPU stated its arm interpreted and the
    run's was one it never drew (row 8750's MissingTruth)."""
    return not tier_wire.preparing() and jax.default_backend() != "gpu"


def rime_routes(chip: str) -> contextlib.AbstractContextManager[None]:
    """Within the block, Rime's launches chosen as on a `chip` GPU (`generation.assumed`'s `rime`), each run
    where the process places it: off a GPU, each composite's meaning (the decomposition XLA inlines), its
    reverse the one the launch states."""
    return generation.assumed(chip, interpreted=True, rime=True)


TOPOLOGY = tier_wire.TOPOLOGY

RIME_LAUNCHES = pytest.mark.skipif(
    not composites.rime_composites_supported(),
    reason="a witness of Rime's own launch, a composite this jaxlib lowers none of (an aarch64 host's): its "
           "calls take XLA's arithmetic there, each route stating Rime's refusal (rime_runtime, "
           "test_rime_composites' fallback contract)")
"""The mark of a witness of Rime's own launch (`rime.*`), which a jaxlib lowering no Rime composite
(`composites.rime_composites_supported`) never takes."""
"""The node's GPUs' serialized topology, the tier's contract's variable (`tier_wire.TOPOLOGY`)."""


def node_target():
    """The node's GPU (`TOPOLOGY`): its generation, its kind's (`generation.gpu_target`), and the facts its
    serialized device states of itself, its multiprocessors and its block's shared memory among them
    (`generation.runtime_facts`), read with no GPU visible, as a prepare runs, so nothing of the CUDA
    driver's: what its run's load holds the programs to (`BuildTarget.held`). `here` reads it as this module
    imports, which gpu_flow imports in turn: it holds nothing of the flows' module, whose import takes
    gpu_flow's (row 9540)."""
    from jax.experimental import topologies

    # The CUDA plugin, which a serialized topology deserializes through, initialized with no GPU and no
    # client (`dew.training.ahead.host_gpus`).
    generation.compile_only_gpus("sm80", 1)
    device = topologies.TopologyDescription.deserialize(Path(os.environ[TOPOLOGY]).read_bytes()).devices[0]
    return generation.runtime_facts(generation.gpu_target(device.device_kind), device,
                                    read=lambda ordinal, attribute: None)


def node_topology(path: Path, gpu: str = "sm80") -> Path:
    """`path` holding a node's serialized topology (`TOPOLOGY`'s, `node_target`'s), one compile-only GPU of
    generation `gpu` serialized as a host serializes its own: a prepare's node in a CPU process."""
    from jax.experimental import topologies

    path.write_bytes(topologies.TopologyDescription(list(generation.compile_only_gpus(gpu, 1))).serialize())
    return path


def here() -> str:
    """This process's device generation as its kernels run: the node's GPU's in a GPU tier part's prepare
    (`node_target`), whose default device, a compile-only GPU, states no generation of its own, so a cell
    pinned to the node's generation prepares there as its run runs it (train 1013's review F4); else its
    device's. The one prepare-aware reading of it: `runnable`, `lowers_as` and every matrix case's pin (a
    `skipif` its module evaluates at import, rows 7868 and 7886) read it."""
    if tier_wire.preparing():
        return node_target().generation
    return generation.device_generation()


_ON_CPU = here() == "cpu"
INTERPRETS = pytest.mark.skipif(not _ON_CPU,
                                reason="interprets the Mosaic GPU kernels, which a CPU process alone does")
COMPILES_ON_CPU = pytest.mark.skipif(
    not _ON_CPU,
    reason="compiles kernels ahead for compile-only GPUs, a CPU process's work (no GPU is held "
           "for host compiles), judging each by every CUDA build's ptxas, whose nvcc wheels the CPU "
           "environment alone installs; a GPU process's Mosaic prints a module's PTX at its first compile "
           "alone, so the gate's re-run of a module it compiled for its own device reads none (EM-GAC, rows "
           "7355/7356, 29b3c8921)")
"""A mark placing a resource gate (`kernel_compile.mosaic_failures`) of kernels compiled ahead for
compile-only GPUs in a CPU process, where its every build's ptxas is installed and each module's PTX is
printed for it."""
def pinned(case_generation: str):
    """A matrix case's pin (`pytest.param(case, marks=pinned(...))`): its cell skips unless this device's
    generation (`here`, the node's in a GPU part's prepare) is the case's, `case_generation`."""
    return pytest.mark.skipif(here() != case_generation,
                              reason=f"a {case_generation} cell runs on its own device alone")


def runnable(name: str) -> bool:
    """Whether this process runs the kernels `generation.assumed(name)` routes to: a CPU any (it
    interprets them); a TPU its own generation's; a GPU Hopper's warpgroup kernels only if it is that
    generation (capability 9.0 alone has the instructions), and any other generation's only if no newer than
    itself and its block
    holds the shared memory `name`'s launches are sized to (an L4's 99 KiB do not an A100's 163)."""
    current = here()
    if not current.startswith("sm") or targets.capability(name) is None:
        # A TPU's launches a CPU interprets, and that TPU runs.
        return current in ("cpu", name)
    if generation.gpu_target(name).wgmma:
        return name == current
    return (targets.capability(name) <= targets.capability(current)
            and targets.shared_budget(generation.gpu_target(name))
            <= targets.shared_budget(generation.gpu_target(current if tier_wire.preparing() else None)))


def runs(name: str):
    """A mark skipping a test that runs kernels under `generation.assumed(name)` where this process
    cannot (`runnable`)."""
    return pytest.mark.skipif(not runnable(name),
                              reason=f"runs {name}'s kernels, which this process's device does not")


def lowers_as(name: str) -> bool:
    """Whether this process runs `name`'s Mosaic GPU kernels as `name` lowers them: where it runs them
    (`runnable`), on a CPU, or on a GPU that copies as `name` does. Mosaic GPU lowers a kernel for the
    process's own device, each copy by its architecture (TMA from Hopper, cp.async before:
    `plgpu.copy_gmem_to_smem`), so an A100's pipelines on an H100 are another kernel, and their cp.async
    waits are refused there ("wait_gmem_to_smem is only supported on pre-Hopper GPUs", main's GH200 tier,
    709ddea7a)."""
    if not runnable(name):
        return False
    current = here()
    return current == "cpu" or targets.architecture(name).tma == targets.architecture(current).tma


def lowers(name: str):
    """A mark skipping a test that lowers `name`'s Mosaic GPU kernels where this process does not run
    them as `name` lowers them (`lowers_as`): Mosaic GPU checks a kernel against the process's own device
    (an A100's 166912 bytes of shared memory refuse an H100's tile) and lowers its copies for it."""
    return pytest.mark.skipif(not lowers_as(name),
                              reason=f"lowers {name}'s Mosaic GPU kernels, which this process's device "
                                     "does not run as they lower")


COMPILES_FOR_TPU = pytest.mark.skipif(
    not (jax.default_backend() == "tpu"
         or (jax.default_backend() == "cpu" and importlib.util.find_spec("libtpu") is not None)),
    reason="compiles for a compile-only TPU, which libtpu does in a CPU process with it installed, or a TPU")
"""A mark skipping a test that compiles kernels for a TPU (`kernel_compile.compile_tpu_kernels`) where this
process cannot: a GPU host's process has no TPU toolchain."""


def generations(*names: str) -> list:
    """`names` as parameters, each marked `runs`, for a test parametrized over assumed generations."""
    return [pytest.param(name, marks=runs(name)) for name in names]


def interpreted_projection(x, kernel, group_sizes, dtype, precision=None):
    """`moe.expert_projection` on the GEMM template's kernels, which a CPU process interprets as the GPU
    `generation.assumed` names (the template's explicit interpreter, `interpret_on_cpu`; product code
    never asks for it): the projection's law, its launches each selected as on that GPU."""
    compute = canonicalize_dtype(x, kernel, dtype=dtype)
    return gemm.gemm(x, kernel, group_sizes, compute=compute, out_dtype=compute,
                         precision=precision, interpret_on_cpu=True)


CUBLAS = {"xla_gpu_enable_triton_gemm": False,
          options.DISABLED_PASSES: options.RIME_REWRITER_PASS}
"""XLA's options that make its GEMMs cuBLAS's at any lane flag: its Triton GEMMs and Rime rewriter off."""


def cublas_compiled(fn, call: str):
    """`fn`, a program whose dots are a library's GEMMs, compiled as cuBLAS runs each (`CUBLAS`): a library
    arm held to cuBLAS's on the same inputs (docs/design/testing.md). On a GPU the executable that runs it is
    checked (`truths_ahead.library_arm`) to call cuBLAS's `call` and to run no dot of XLA's own, fused or
    not, so no lane flag or fusion choice gives it another GEMM: `__cublas$lt$matmul`, as XLA calls a GEMM
    through cuBLASLt on a Hopper (a deviceless sm90 compile's), cuBLASLt's FP8 `__cublas$lt$matmul$f8`.
    The gate checks it where it runs (`assert_as_exact`): the prepared executable as its run loads it
    (`truths_ahead.CompiledTruths._site`), else its run's own compile (`arm_store._library_checked`), never
    a compile beside it (row 14096). On a CPU its dots are XLA's own."""
    from reference_error import without_ynn
    from truths_ahead import library_arm

    return library_arm(without_ynn(fn, compiler_options=CUBLAS), call)


ONE_MULTIPROCESSOR = generation.gpu_target("sm90").replace(multiprocessors=1)
"""An H100's facts on one multiprocessor (`generation.assumed`, interpreted): a persistent launch's programs
as many as one multiprocessor holds, fewer than a call's tiles, each walking several in turn
(`templates.recurrence.mainloop._persisted`)."""

PRODUCTION = ("qwen3.5-27b-gdn", "kimi-linear-kda")
"""The geometries whose 16-bit calls the recurrence resource gate requires to derive tiles on every family,
Dew's production cells (tests/test_recurrence_mosaic.py's `production_refusals`)."""

class Refusal(NamedTuple):
    """A declared refusal of a production geometry's 16-bit training (`FAST_BACKWARD_REFUSED`): the open row
    tracking it, and the launches whose spill it covers (`spills`: a derivation refused when every config's
    compile spilled one of them, `refusals.refused_at`), or none for its fast backward refused by its model
    (`template.backward_holds`)."""

    row: int
    spills: frozenset[str] = frozenset()


FAST_BACKWARD_REFUSED: dict[tuple[str, str, bool], Refusal] = {}
"""The production geometries' 16-bit training refused on a target, over packed documents or one row
(`bool`), its gradient the port's or the portable math's there, each as declared (`Refusal`). The gate fails
a refusal not declared here, one past its declaration (a backward's model where it declares spills, a spill
of a launch it does not name), and a declared one that holds again, so a declaration retires with its row
(`production_refusals`). Qwen3.5-27B's packed training on an sm120, whose keys' backward spilled 8 bytes at
255 registers, retired with its key block narrowed (`template.Mosaic._narrowed`, row 13064)."""


def production_refusals(target, group: tuple, refused: list[str], spilled: set[str]) -> list[str]:
    """The recurrence resource gate's failures of `group` (`GATE_GROUPS`') on `target` over the calls it
    refused (`refused`) and the kernels its step-down refused for spilling (`spilled`): a production
    geometry's 16-bit call that derived no tiles, or whose fast backward was refused, past what
    `FAST_BACKWARD_REFUSED` declares of it; and, where it declares a refusal, a training group at its derived
    tiles that refused nothing."""
    name, dtype, training, packed, variant = group
    if name not in PRODUCTION or dtype != jnp.bfloat16:
        return []
    declared = FAST_BACKWARD_REFUSED.get((name, str(target), bool(packed))) if training else None
    if declared is not None and not isinstance(variant, int) and not refused:
        return [f"{name}{' packed' if packed else ''} on {target}: its training holds; strike it from "
                f"FAST_BACKWARD_REFUSED (row {declared.row})"]

    def covered(case: str) -> bool:
        if declared is None:
            return False
        if "fast backward" in case:
            return not declared.spills
        # A launch's kernel its name, or its name and a variant's suffix (`name__...`).
        return bool(spilled) and all(any(kernel == launch or kernel.startswith(launch + "__")
                                         for launch in declared.spills) for kernel in spilled)

    return [f"{case}: its fast backward does not hold, no open row declaring it" if "fast backward" in case
            else f"{case}: no tiles derived (spilled: {sorted(spilled)})"
            for case in refused if not covered(case)]


def on_the_host():
    """The host's CPU as the default device: where a cell's interpreted kernels and eager host work run, a
    GPU tier's prepare computing on no device (its default a compile-only GPU), and an interpreter's
    callbacks making no program its store holds (`reference_error.ahead_arm`)."""
    return jax.default_device(jax.devices("cpu")[0])


@contextlib.contextmanager
def on_a_v5e():
    """A TPU v5e's abstract mesh and target, its modules lowered from the host's CPU: a TPU module's lowering
    reads its default device's backend, which a tier's prepare's compile-only GPU is none of, and its
    target, which that prepare assumes its node's GPU for."""
    from jax.sharding import AbstractDevice, AbstractMesh

    device = AbstractDevice(device_kind=targets.TARGETS["v5e"].device_kind, num_cores=1, platform="tpu")
    with on_the_host(), generation.assumed("v5e"), jax.sharding.use_abstract_mesh(
            AbstractMesh((1,), ("data",), abstract_device=device)):
        yield


def pulled_across_forms(fn, primals: tuple, cotangent) -> dict:
    """`fn`'s pullback of `cotangent` at `primals`, formed (`jax.vjp`) under each of the run's forms
    (`numerics.Numerics.forms`) and called under each, as a program calls a pullback wherever it holds it:
    `{(formed, called): gradients}`."""
    from dew.nn.numerics import Numerics

    found = {}
    for formed in ("fast", "accurate"):
        with generation.run_precision(Numerics(forms=formed)):
            _, pullback = jax.vjp(fn, *primals)
        for called in ("fast", "accurate"):
            with generation.run_precision(Numerics(forms=called)):
                found[formed, called] = jax.device_get(pullback(cotangent))
    return found


def assert_pulled_as_formed(found: dict) -> None:
    """Each pullback of `pulled_across_forms` the one its primal's forms give, bit for bit, wherever it is
    called; the two forms' pullbacks apart, so the check reads a difference the forms make."""
    import numpy as np

    def leaves(key):
        return [np.asarray(leaf) for leaf in jax.tree.leaves(found[key])]

    for formed, other in (("fast", "accurate"), ("accurate", "fast")):
        for got, want in zip(leaves((formed, other)), leaves((formed, formed)), strict=True):
            np.testing.assert_array_equal(got, want, err_msg=f"formed {formed}, called {other}")
    assert any(not np.array_equal(fast, accurate) for fast, accurate in
               zip(leaves(("fast", "fast")), leaves(("accurate", "accurate")), strict=True)), (
        "the forms' pullbacks agree: the draw reads no difference they make")
