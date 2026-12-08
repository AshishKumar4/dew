"""The attention template's launches certified before their programs compile (`report.certified`): a
refused backward taking another route; a launch's kernels named alike on every part of a generation and
size, certified once a machine, its stored verdict read where its ptxas build assembles and in a tree edited
outside its kernels; a program's launches compiled beside its trace; a refused launch stating its model;
a spilling ladder certifying its ends; a start running the kernels its launches certified. Split from
tests/test_attention_mosaic_compile.py, whose length passed SLOP009's."""


import dataclasses
import os
import shlex
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU
from jax.sharding import Mesh
from test_attention_mosaic_compile import _gated_backward

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic, resources

pytestmark = pytest.mark.kernel


CERTIFIED_FORWARD = """
import json
import jax
import jax.numpy as jnp
from kernel_compile import lowered_for
from dew.nn.kernels.templates import attention as template, attention_mosaic, report
from dew.nn.kernels.generation import compile_only_gpus

tokens, heads, kv_heads, width = 640, 4, 2, 128
spans = template.spans(tokens, tokens, 1, causal=True)
query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
with report.certifying(compile_only_gpus("sm90")[0]):
    lowered_for(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None), (query, key, key), "sm90")
print(json.dumps([[found.op, found.stored, {name: module for name, (module, _) in found.kernels.items()}]
                  for found in report.certifications()]))
"""
"""A start's lowering of an H100's attention forward in a process of its own, each launch certified on a
compile-only H100: each certification's op, whether its verdict was read back, and its kernels' modules."""


VERDICT_KEYS = """
import json
import sys
from dew.nn.kernels.templates import report

print(json.dumps({target: report._verdict_key("launch", 1, False, None, target)
                  for target in sys.argv[1:]}))
"""
"""One launch's verdict key (`report._verdict_key`) for each compile target its arguments name, in a process
of its own: what decides it read afresh."""


BUILDS = ("Build cuda_12.9.r12.9/compiler.00000001_0", "Build cuda_12.9.r12.9/compiler.00000002_0")
"""Two builds a ptxas states of itself (`_ptxas_stating`)."""


def _ptxas_stating(directory: Path, build: str | None) -> None:
    """A ptxas in `directory`'s bin that states `build` as its own (`--version`'s last line), its other lines
    the installed ptxas's, and assembles as that one does; with `build` None, one whose `--version` fails."""
    from jax._src.lib import cuda_path

    assert cuda_path is not None, "no installed ptxas to assemble with"
    installed = shlex.quote(os.path.join(cuda_path, "bin", "ptxas"))
    stated = ("exit 1" if build is None else
              f"{installed} --version | sed '$d'; echo {shlex.quote(build)}; exit 0")
    ptxas = directory / "bin" / "ptxas"
    ptxas.parent.mkdir(parents=True, exist_ok=True)
    ptxas.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then {stated}; fi\nexec {installed} "$@"\n')
    ptxas.chmod(0o755)


@COMPILES_ON_CPU
def test_a_launchs_kernels_are_named_alike_on_every_part_of_one_generation_and_size():
    """An attention forward traced for an H100 and for a GH200, two parts of sm90 of one size (their
    multiprocessors and shared memory), emits the same kernels, and names them alike: a kernel's name
    digests what its emission reads (`report.named`), not the part's name nor its prices, so a step compiled
    ahead on a compile-only H100 (the generation's canonical part) is the program a GH200 runs. The forward's
    launch held the target whole among its static facts, and a GH200's run named all six of its forward
    kernels apart from its build's, every program holding them missed (row 8372, M-MC-27-3f)."""
    from dew.nn.kernels.lowered import kernel_calls

    tokens, heads, kv_heads, width = 640, 4, 2, 128
    spans = template.spans(tokens, tokens, 1, causal=True)
    query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)

    def named(part: str) -> list[tuple[str, str | None]]:
        # Lowered for a compile-only GPU of the generation as `kernel_compile.lowered_for` lowers, within the
        # part's own facts (`assumed` of its target, which `lowered_for`'s generation would replace).
        from jax.experimental.mosaic.gpu import core as mgpu_core
        from jax.sharding import NamedSharding, PartitionSpec

        target = generation.gpu_target(part)
        mesh = Mesh([generation.compile_only_gpus("sm90")[0]], ("x",))
        placed = [jax.ShapeDtypeStruct(spec.shape, spec.dtype, sharding=NamedSharding(mesh, PartitionSpec()))
                  for spec in (query, key, key)]
        with (generation.assumed(target), jax.sharding.use_abstract_mesh(mesh.abstract_mesh),
              mgpu_core.artificial_shared_memory_limit(target.shared_limit)):
            lowered = jax.jit(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None)).trace(
                *placed).lower()
        # Each kernel by its name and the digest of its launch the name carries (`report.named`).
        return sorted((call.name, call.launch) for call in kernel_calls(lowered, unrun=True))

    h100, gh200 = generation.gpu_target("NVIDIA H100 80GB HBM3"), generation.gpu_target("NVIDIA GH200 480GB")
    assert (h100.generation, h100.multiprocessors, h100.shared_limit) == (
        gh200.generation, gh200.multiprocessors, gh200.shared_limit)
    names = named("NVIDIA H100 80GB HBM3")
    assert names and all(launch for _, launch in names), names
    assert names == named("NVIDIA GH200 480GB"), names


@COMPILES_ON_CPU
def test_a_launch_two_builds_judge_compiles_alone_once_and_takes_each_judges_verdict(tmp_path):
    """Within `report.judged_alike`, an H100 forward certified under one build's judge and then another's (a
    compile gate's two CUDA builds, `report.judging`, each its own verdicts' store) is compiled alone once,
    the second judge remaking its own copy of that compile's kernels: each verdict its own judge's, the
    second holding where the first refused every kernel in place. In a process of its own, whose Mosaic
    compiles are the H100's alone."""
    from process_support import fresh

    found = fresh(JUDGED_ALIKE, cache_dir=tmp_path / "cache")
    assert found["verdicts"][0] and set(found["verdicts"][0]) == {1} and found["verdicts"][1] == [], found
    assert found["compiles"][0] >= 1 and found["compiles"][1] == 0, found


JUDGED_ALIKE = """
import contextlib
import dataclasses
import json
import tempfile
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention as a, attention_mosaic as am, report


class Judged:
    # A certification's judge (`report.Judge`): each kernel kept as compiled, or where `refusing` refused
    # (`Binary.blocked`) in the dict it is handed.
    def __init__(self, *, refusing):
        self.refusing = refusing

    @contextlib.contextmanager
    def compiling(self):
        yield

    def __call__(self, kernels):
        for name, (module, binary) in list(kernels.items()):
            if self.refusing:
                kernels[name] = (module, dataclasses.replace(binary, blocked=1))
        return kernels


compiles = []
jax.monitoring.register_event_duration_secs_listener(
    lambda event, duration, **_: compiles.append(event)
    if event == "/jax/core/compile/backend_compile_duration" else None)
device = generation.compile_only_gpus("sm90")[0]
placed = NamedSharding(Mesh([device], ("x",)), PartitionSpec())
q, k = [jax.ShapeDtypeStruct((1, 640, heads, 128), jnp.bfloat16, sharding=placed) for heads in (4, 2)]
verdicts, counts = [], []
with generation.assumed("sm90"), report.certifying(device):
    op, args = am._forward_call(q, k, k, a.spans(640, 640, 1, causal=True), None, scale=None,
                                natural=am.NATURAL, bounded=True)
    ba = op.bind(*args, interpret=False, residuals=a.Kept.NONE)
    config = op.derived(ba, generation.gpu_target())
    with report.judged_alike():
        for build, judge in (("cuda13", Judged(refusing=True)), ("cuda12", Judged(refusing=False))):
            before = len(compiles)
            with (tempfile.TemporaryDirectory() as kept, tuning.verdicts_kept_in(kept), report.refusals(),
                  report.judging(build, judge)):
                refused = report.certified(op, ba, config)
            verdicts.append([binary.blocked for binary in refused])
            counts.append(len(compiles) - before)
print(json.dumps({"verdicts": verdicts, "compiles": counts}))
"""


@COMPILES_ON_CPU
def test_a_trees_refusal_published_as_a_launch_compiles_alone_is_never_its_kernels_own(tmp_path):
    """An H100 forward certified (`report.certified`) while another process's program compile publishes a
    refusal under its tree's key, after its tree's and its kernels' lookups missed: the launch takes the
    tree's refusal, and its kernels' key holds the acceptance its compile alone measured, so another tree of
    those kernels is not refused a working config unassembled (`report._published`, row 15489's fix; its
    witness through certification, row 15526). In a process of its own, whose Mosaic compiles are the
    H100's alone."""
    from process_support import fresh

    found = fresh(TREE_REFUSED_MEANWHILE, cache_dir=tmp_path / "cache")
    assert found["measured"] == [False], found
    assert found["taken"] and set(found["taken"]) == {True}, found
    assert found["kernels"] == [False], found


TREE_REFUSED_MEANWHILE = """
import dataclasses
import json
import tempfile
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention as a, attention_mosaic as am, report

device = generation.compile_only_gpus("sm90")[0]
placed = NamedSharding(Mesh([device], ("x",)), PartitionSpec())
q, k = [jax.ShapeDtypeStruct((1, 640, heads, 128), jnp.bfloat16, sharding=placed) for heads in (4, 2)]
storing, written = tuning.store_verdict, []


def recorded(target, key, verdict):
    written.append(key)
    return storing(target, key, verdict)


tuning.store_verdict = recorded
with generation.assumed("sm90"), report.certifying(device):
    op, args = am._forward_call(q, k, k, a.spans(640, 640, 1, causal=True), None, scale=None,
                                natural=am.NATURAL, bounded=True)
    ba = op.bind(*args, interpret=False, residuals=a.Kept.NONE)
    config = op.derived(ba, generation.gpu_target())
    target = report.verdict_target(device)
    identity = report._identity(op, ba, generation.gpu_target())
    tree = report._verdict_key(identity, config, report._reversed(op), report.op_provenance(op, ba.arguments),
                               target)
    with tempfile.TemporaryDirectory() as kept, tuning.verdicts_kept_in(kept), report.refusals():
        report.certified(op, ba, config)
        accepted = tuning.stored_verdict(target, tree)
    refusal = {name: (module, dataclasses.replace(binary, blocked=1))
               for name, (module, binary) in accepted.items()}

    def alone(lowered, compiled):
        # Another process's program compile refused its tree meanwhile.
        storing(target, tree, refusal)
        return compiled(lowered)

    report._CERTIFIED.clear()
    written.clear()
    with (tempfile.TemporaryDirectory() as kept, tuning.verdicts_kept_in(kept), report.refusals(),
          report.compiling_alone(alone)):
        taken = report.certified(op, ba, config)
        (own,) = {key for key in written if key != tree}
        held = tuning.stored_verdict(target, own)
print(json.dumps({"measured": sorted({binary.refused for _, binary in accepted.values()}),
                  "taken": [binary.refused for binary in taken],
                  "kernels": sorted({binary.refused for _, binary in held.values()})}))
"""


@pytest.fixture(scope="module")
def certified_forward(tmp_path_factory):
    """One cold sm90 `CERTIFIED_FORWARD` certification into an isolated store, copied per test so warm-reuse
    and changed-kernel tests share the cold compile without mutating each other's store
    (`shared_setup("certified_forward")`)."""
    from process_support import fresh, keeping_picks

    base = tmp_path_factory.mktemp("certified_forward")
    xla, cache = base / "xla", base / "cache"
    cold = fresh(CERTIFIED_FORWARD, cache_dir=xla, flags=keeping_picks(),
                 variables={"XDG_CACHE_HOME": str(cache)})
    return xla, cache, cold


@COMPILES_ON_CPU
@pytest.mark.shared_setup("certified_forward")
def test_a_launch_is_certified_once_a_machine(tmp_path, certified_forward):
    """A launch certified by one process (`report.certified`: compiled alone, its verdict stored with the
    kernel picks) is certified in the next on the same machine by its stored verdict, nothing compiled, the
    same kernels by module: a warm start pays nothing to certify."""
    from process_support import fresh, keeping_picks

    def certified(found: list) -> list:
        return sorted((op, sorted(modules.items())) for op, _, modules in found)

    base_xla, base_cache, cold = certified_forward
    xla, cache = tmp_path / "xla", tmp_path / "cache"
    shutil.copytree(base_xla, xla)
    if base_cache.exists():
        shutil.copytree(base_cache, cache)
    warm = fresh(CERTIFIED_FORWARD, cache_dir=xla, flags=keeping_picks(),
                 variables={"XDG_CACHE_HOME": str(cache)})
    assert cold and not any(stored for _, stored, _ in cold), cold
    assert all(stored for _, stored, _ in warm), warm
    assert certified(warm) == certified(cold)


@COMPILES_ON_CPU
@pytest.mark.shared_setup("certified_forward")
def test_a_launchs_native_shared_verdict_is_reused_but_a_changed_kernel_is_not(tmp_path, certified_forward):
    """Fresh processes read certificates from the shared native cache. A change to the lowered kernel's
    logit scale changes its certification key, even with the same directory."""
    from process_support import REPO_ROOT, fresh, keeping_picks

    base_xla, base_cache, cold = certified_forward
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    native, cache = tmp_path / "native", tmp_path / "cache"
    shutil.copytree(base_xla, native)
    if base_cache.exists():
        shutil.copytree(base_cache, cache)

    def run() -> list:
        return fresh(CERTIFIED_FORWARD, cache_dir=native, flags=keeping_picks(), source=tree,
                     variables={"XDG_CACHE_HOME": str(cache)})

    warm = run()
    assert cold and not any(stored for _, stored, _ in cold), cold
    assert warm and all(stored for _, stored, _ in warm), warm
    scaled = tree / "dew" / "nn" / "kernels" / "templates" / "attention.py"
    scaled.write_text(
        scaled.read_text()
        + "\n_witness_logit_scale = logit_scale\n"
        + "def logit_scale(width: int, scale: float | None) -> float:\n"
        + "    return 0.5 * _witness_logit_scale(width, scale)\n")
    changed = run()
    assert changed and not any(stored for _, stored, _ in changed), changed


@COMPILES_ON_CPU
def test_a_launchs_stored_verdict_is_read_where_its_ptxas_build_assembles_and_not_another(tmp_path):
    """A launch certified by one process is certified by its stored verdict in the next where the same ptxas
    build assembles its kernels, and again where another build does at the same path: the ptxas Mosaic GPU
    names (`_get_assembler`, its CUDA root's: here `CUDA_ROOT`'s, a path holding a parenthesis and a comma,
    which JAX's CUDA directory takes and hands Mosaic GPU, `MOSAIC_GPU_CUDA_ROOT`) judges a kernel's spills
    and serialized products, so its build keys the verdict (row 10782: the lowered key named none). The nvcc
    wheels named it before, never a system CUDA's ptxas (row 7309), and `CUDA_HOME` before jax 0.12.2.post9,
    which reads it for no assembler."""
    from process_support import fresh, keeping_picks

    home = tmp_path / "CUDA (13), local"

    def run() -> list:
        return fresh(CERTIFIED_FORWARD, cache_dir=tmp_path / "xla", flags=keeping_picks(),
                     variables={"CUDA_ROOT": str(home), "XDG_CACHE_HOME": str(tmp_path / "cache")})

    _ptxas_stating(home, BUILDS[0])
    cold, warm = run(), run()
    _ptxas_stating(home, BUILDS[1])
    reassembled = run()
    assert cold and not any(stored for _, stored, _ in cold), cold
    assert all(stored for _, stored, _ in warm), warm
    assert reassembled and not any(stored for _, stored, _ in reassembled), reassembled


@COMPILES_ON_CPU
def test_a_cuda_targets_verdict_key_names_the_ptxas_jax_gives_xla_and_none_stating_no_build(tmp_path):
    """XLA assembles a Pallas-Triton kernel with the ptxas in the CUDA directory JAX gives each compile
    (`CUDA_ROOT`'s here, Mosaic GPU's too): a CUDA target's verdict key names that
    ptxas's build, so another build at the same path keys a launch afresh, and one stating none (its
    `--version` failing) keys it nowhere, its verdict unstored, where certifying the launch raised (row
    7309)."""
    from process_support import fresh

    root = tmp_path / "cuda"

    def key(build: str | None) -> str | None:
        _ptxas_stating(root, build)
        return fresh(VERDICT_KEYS, "sm90", variables={"CUDA_ROOT": str(root)})["sm90"]

    first, other, again, unstated = (key(build) for build in (*BUILDS, BUILDS[0], None))
    assert first is not None and other is not None and first == again != other
    assert unstated is None


EDITED_FORWARD = """
import jax
lowered, compiled = [], []


def heard(event, seconds, *, fun_name="", **_):
    if fun_name.startswith("jit(certified_"):
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration":
            lowered.append(fun_name)
        elif event == "/jax/core/compile/backend_compile_duration":
            compiled.append(fun_name)


jax.monitoring.register_event_duration_secs_listener(heard)
""" + CERTIFIED_FORWARD.replace("print(json.dumps([[", "print(json.dumps([lowered, compiled, *[[", 1).replace(
    "for found in report.certifications()]))", "for found in report.certifications()]]))", 1)
"""`CERTIFIED_FORWARD`, first naming each certification program it lowered and each it compiled."""


HOOKED_FORWARD = EDITED_FORWARD.replace("import jax\n", "import jax\n\n\ndef capped(s, q_pos, k_pos):\n"
                                        "    return 30.0 * jax.numpy.tanh(s / 30.0)\n", 1).replace(
    "attention_mosaic.forward(q, k, v, spans, None)",
    "attention_mosaic.forward(q, k, v, spans, template.Hooks(score=hooks.Hook(capped)))", 1).replace(
    "from dew.nn.kernels.templates import attention as template, attention_mosaic, report",
    "from dew.nn.kernels.templates import attention as template, attention_mosaic, hooks, report", 1)
"""`EDITED_FORWARD` of a launch with a score hook (a soft cap)."""


@COMPILES_ON_CPU
def test_a_launch_is_certified_by_its_kernels_verdict_in_a_tree_edited_outside_them(tmp_path):
    """A launch certified by one process is certified in the next on the same machine by its stored verdict
    though Dew's code changed: outside the launch's code (`report.launch_code`: a trainer's), read before it
    traces, nothing lowered; in its op's module, outside its kernels (`report._lowered_verdict_key`), the
    launch lowered, its kernels the same, and their verdict read, compiling none. Keyed by Dew's whole code
    alone, every commit compiled every launch of a start again (row 8650: 23 of an edited tree's 51 seconds
    certifying a hybrid decoder's step ahead, FS-8650-SPLIT), and lowered each (row 10743). A launch with a
    hook, which its identity traces at one tile alone, keys on all of Dew's code: an edit anywhere lowers it
    again."""
    from process_support import REPO_ROOT, fresh, keeping_picks

    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))

    def run(script: str = EDITED_FORWARD) -> list:
        return fresh(script, cache_dir=tmp_path / "xla", flags=keeping_picks(), source=tree,
                     variables={"XDG_CACHE_HOME": str(tmp_path / "cache")})

    def edited(*parts: str) -> None:
        path = tree.joinpath("dew", *parts)
        path.write_text(path.read_text() + "\n# edited\n")

    def certified(found: list) -> list:
        return sorted((op, sorted(modules.items())) for op, _, modules in found)

    _, cold_compiled, *cold = run()
    assert cold and cold_compiled and not any(stored for _, stored, _ in cold), cold
    assert run(HOOKED_FORWARD)[1]
    edited("training", "rungs.py")
    lowered, compiled, *elsewhere = run()
    assert all(stored for _, stored, _ in elsewhere) and certified(elsewhere) == certified(cold), elsewhere
    assert (lowered, compiled) == ([], [])
    lowered, compiled, *hooked = run(HOOKED_FORWARD)
    assert hooked and all(stored for _, stored, _ in hooked) and lowered and not compiled, (lowered, hooked)
    edited("nn", "kernels", "templates", "attention_mosaic.py")
    lowered, compiled, *op_edited = run()
    assert all(stored for _, stored, _ in op_edited) and certified(op_edited) == certified(cold), op_edited
    assert lowered and not compiled, (lowered, compiled)


CERTIFIED_PROGRAM = """
import json
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.templates import report

tokens, heads, kv_heads, width = 1600, 4, 2, 128
device = compile_only_gpus("sm90")[0]
placed = NamedSharding(Mesh([device], ("x",)), PartitionSpec())
query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16, sharding=placed)
key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16, sharding=placed)

def loss(query, key, value):
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
    return jnp.sum(attended.astype(jnp.float32))

import threading

compiled_on = []

def heard(event, seconds, **_):
    if event == "/jax/core/compile/backend_compile_duration":
        compiled_on.append(threading.current_thread().name)

jax.monitoring.register_event_duration_secs_listener(heard)
try:
    with generation.assumed("sm90"), report.certifying(device), report.refusals():
        owned_program(jax.grad(loss, argnums=(0, 1, 2))).compiled(query, key, key)
finally:
    jax.monitoring.unregister_event_duration_listener(heard)
print(json.dumps({"certs": [[found.op, found.stored, bool(found.refused),
                             {name: module for name, (module, _) in found.kernels.items()}]
                            for found in report.certifications()],
                  "compiled_on": compiled_on}))
"""
"""A training step compiled through Dew's compile point (`OuterProgram.compiled`) in a process of its own,
each attention launch certified on a compile-only H100."""


@COMPILES_ON_CPU
def test_a_programs_launches_compile_beside_its_trace(tmp_path):
    """A training step compiled through Dew's compile point (`OuterProgram.compiled`) certifies its
    attention launches beside its trace on `dew-certify` threads (`report.certifying_aside`) on a cold
    isolated store and reads stored verdicts on a warm repeat without refusing any launch (rows 10802,
    10834)."""
    from process_support import fresh, keeping_picks

    def certified(found: list) -> list:
        return sorted((op, sorted(modules.items())) for op, _, _, modules in found)

    cold = fresh(CERTIFIED_PROGRAM, cache_dir=tmp_path, flags=keeping_picks())
    warm = fresh(CERTIFIED_PROGRAM, cache_dir=tmp_path, flags=keeping_picks())
    cold_certs, warm_certs = cold["certs"], warm["certs"]
    assert cold_certs and not any(refused for _, _, refused, _ in cold_certs), cold_certs
    assert not any(stored for _, stored, _, _ in cold_certs), cold_certs
    aside = [name for name in cold["compiled_on"] if name.startswith("dew-certify")]
    assert len(aside) == len(cold_certs) > 0, cold["compiled_on"]
    assert warm_certs and all(stored for _, stored, _, _ in warm_certs), warm_certs
    assert not any(refused for _, _, refused, _ in warm_certs), warm_certs
    assert certified(warm_certs) == certified(cold_certs)


REFUSED_MISSES = """
import dataclasses
import json
from test_attention_mosaic_compile import _gated_backward
from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.templates import report

op, arguments, derived = _gated_backward("sm90", 64, accurate=True)
config = dataclasses.replace(derived, block_q=128)
with generation.assumed("sm90"), report.certifying(compile_only_gpus("sm90")[0]), report.refusals():
    refused = report.certified(op, arguments, config)
    report.missed(op, arguments, config, refused, stepped=True)
    missed = [miss for miss in report.misses() if miss.op == type(op).__name__ and miss.config == config]
print(json.dumps({"stored": [found.stored for found in report.certifications()],
                  "misses": sorted(repr(miss) for miss in missed)}))
"""
"""`test_a_refused_launch_states_its_model_beside_the_assemblers_registers`'s refusal in a process of its
own: whether its verdict was read back from its store, and each refused kernel's miss as its process recorded
it."""


@COMPILES_ON_CPU
def test_a_refusal_read_back_from_a_warm_store_states_what_its_certification_did(tmp_path):
    """A refused launch's verdict read back from its store (a warm start, or a task restoring its file's
    bundle from the shared cache) states its refusal as the certification that stored it did: each kernel's
    registers, spill and serialized notes, and the registers its launch's model stated (`Binary.modelled`), so
    a warm store's refusal is a cold one's (a stored refusal held no model, which only a trace in its own
    process stated: the register test failed on a second run on one machine)."""
    from process_support import fresh, keeping_picks

    cold = fresh(REFUSED_MISSES, cache_dir=tmp_path, flags=keeping_picks())
    warm = fresh(REFUSED_MISSES, cache_dir=tmp_path, flags=keeping_picks())
    assert cold["stored"] and not any(cold["stored"]) and all(warm["stored"]), (cold, warm)
    assert cold["misses"] and warm["misses"] == cold["misses"], (cold, warm)


@COMPILES_ON_CPU
def test_a_ladder_holds_no_rung_its_assembler_caps_otherwise():
    """The accurate backward under an alibi hook 64 wide on an H100, at a 128-row query block: its dQ's
    program moves registers there and not at 64 rows, so its kernels assemble under other caps (248 against
    255), and its ladder (`MosaicBackward.ladder`, whose rungs a refusal infers refused) holds no rung whose
    launches' stated caps or register movement differ from its own (row 8467)."""
    op, ba, derived = _gated_backward("sm90", 64, accurate=True, hooks="alibi")
    assert isinstance(derived, attention_mosaic.BackwardTiles), derived
    with generation.assumed("sm90"):
        config = dataclasses.replace(derived, block_q=128)
        dtype = ba.arguments["query"].dtype

        def stated(tiles):
            dq, dkv = op._launch_registers(ba, tiles)
            launches = ((tiles.dkv, dkv),) if tiles.fused else ((tiles, dq), (tiles.dkv, dkv))
            return [(model.cap(1), model.moves) for model in (
                resources.register_model(attention_mosaic.bundle_of(each, dtype), each.consumers, registers,
                                         target=generation.gpu_target())
                for each, registers in launches)]

        assert stated(dataclasses.replace(config, block_q=64)) != stated(config)
        assert all(stated(rung) == stated(config) for rung in op.ladder(ba, config)), op.ladder(ba, config)
