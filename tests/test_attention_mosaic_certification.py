"""Launch certification store, invalidation scope, judge isolation, and ladder caps (`report.certified`)."""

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

from dew.nn.kernels import generation, verdict_store
from dew.nn.kernels.templates import attention as template, attention_mosaic, resources

pytestmark = pytest.mark.kernel
BUILDS = ("Build cuda_12.9.r12.9/compiler.00000001_0", "Build cuda_12.9.r12.9/compiler.00000002_0")

EDITED_FORWARD = """
import json, jax, jax.numpy as jnp
from kernel_compile import lowered_for
from dew.nn.kernels.templates import attention as template, attention_mosaic, hooks, report
from dew.nn.kernels.generation import compile_only_gpus

lowered, compiled = [], []
def heard(event, seconds, *, fun_name="", **_):
    if fun_name.startswith("jit(certified_"):
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration":
            lowered.append(fun_name)
        elif event == "/jax/core/compile/backend_compile_duration":
            compiled.append(fun_name)

jax.monitoring.register_event_duration_secs_listener(heard)
tokens, heads, kv_heads, width = 640, 4, 2, 128
spans = template.spans(tokens, tokens, 1, causal=True)
query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
with report.certifying(compile_only_gpus("sm90")[0]):
    lowered_for(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None), (query, key, key), "sm90")
print(json.dumps([lowered, compiled, *[[found.op, found.stored,
      {name: module for name, (module, _) in found.kernels.items()}] for found in report.certifications()]]))
"""

HOOKED_FORWARD = EDITED_FORWARD.replace(
    "attention_mosaic.forward(q, k, v, spans, None)",
    "attention_mosaic.forward(q, k, v, spans, template.Hooks(score=hooks.Hook("
    "lambda s, q_pos, k_pos: 30.0 * jax.numpy.tanh(s / 30.0))))", 1)

VERDICT_KEYS = """
import json, sys
from dew.nn.kernels.templates import report
print(json.dumps({target: report._verdict_key("launch", 1, False, None, target) for target in sys.argv[1:]}))
"""

JUDGED_AND_TREE = """
import contextlib, dataclasses, json, tempfile, jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from dew.nn.kernels import generation, tuning, verdict_store
from dew.nn.kernels.templates import attention as a, attention_mosaic as am, report

class Judged:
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
            with (tempfile.TemporaryDirectory() as kept, verdict_store.verdicts_kept_in(kept),
                  report.refusals(), report.judging(build, judge)):
                refused = report.certified(op, ba, config)
            verdicts.append([binary.blocked for binary in refused])
            counts.append(len(compiles) - before)

    # Distinct launches can lower to the same kernel. Synchronize the two cache
    # misses before assembly and count actual requests, including failed work.
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from unittest.mock import patch
    from dew.nn.kernels.templates import lowerings

    lowered = report.lowered_launch(op, ba, config, report._certifying_placement(device), False)
    original = lowerings.reserved
    def simultaneous(fail):
        waiting = threading.Event()
        requests = []
        def reserve(*args, **kwargs):
            work, owner = original(*args, **kwargs)
            if not owner:
                waiting.set()
            return work, owner

        def assemble(program, compile):
            requests.append(program)
            if len(requests) > 1:
                waiting.set()
            assert waiting.wait(30), "the other reader did not reach the same assembly"
            if fail:
                raise ValueError("unavailable assembly")
            return compile(program)

        def ask(_):
            with generation.assumed("sm90"):
                return report._assembled_launch(lowered, device)[0]

        with (patch.object(lowerings, "reserved", reserve), report.compiling_alone(assemble),
              patch.object(verdict_store, "stored_verdict", return_value=None),
              ThreadPoolExecutor(2) as pool):
            answers = [pool.submit(ask, n) for n in (0, 1)]
            if fail:
                assert all(isinstance(f.exception(), ValueError) for f in answers)
            else:
                a, b = (f.result() for f in answers)
                assert a and a == b and a is not b
        return len(requests)

    failures, successes = simultaneous(True), simultaneous(False)
    storing, written = verdict_store.store_verdict, []
    def recorded(target, key, verdict):
        written.append(key)
        return storing(target, key, verdict)
    verdict_store.store_verdict = recorded
    target = report.verdict_target(device)
    identity = report._identity(op, ba, generation.gpu_target())
    tree = report._verdict_key(identity, config, report._reversed(op), report.op_provenance(op, ba.arguments),
                               target)
    with tempfile.TemporaryDirectory() as kept, verdict_store.verdicts_kept_in(kept), report.refusals():
        report.certified(op, ba, config)
        accepted = verdict_store.stored_verdict(target, tree)
    refusal = {name: (m, dataclasses.replace(b, blocked=1)) for name, (m, b) in accepted.items()}
    def alone(lowered, compiled):
        storing(target, tree, refusal)
        return compiled(lowered)
    report._CERTIFIED.clear()
    written.clear()
    with (tempfile.TemporaryDirectory() as kept, verdict_store.verdicts_kept_in(kept), report.refusals(),
          report.compiling_alone(alone)):
        taken = report.certified(op, ba, config)
        (own,) = {key for key in written if key != tree}
        held = verdict_store.stored_verdict(target, own)
print(json.dumps({
    "verdicts": verdicts, "compiles": counts, "requests": [failures, successes],
    "measured": sorted({b.refused for _, b in accepted.values()}),
    "taken": [b.refused for b in taken],
    "kernels": sorted({b.refused for _, b in held.values()}),
}))
"""

CERTIFIED_PROGRAM = """
import json, threading, jax, jax.numpy as jnp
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
def loss(q, k, v):
    return jnp.sum(scaled_dot_product_attention(
        q, k, v, causal=True, implementation="template").astype(jnp.float32))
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
print(json.dumps({"certs": [[f.op, f.stored, bool(f.refused), {n: m for n, (m, _) in f.kernels.items()}]
                            for f in report.certifications()], "compiled_on": compiled_on}))
"""

REFUSED_MISSES = """
import dataclasses, json
from test_attention_mosaic_compile import _gated_backward
from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.templates import report

op, arguments, derived = _gated_backward("sm90", 64, accurate=True)
config = dataclasses.replace(derived, block_q=128)
with generation.assumed("sm90"), report.certifying(compile_only_gpus("sm90")[0]), report.refusals():
    refused = report.certified(op, arguments, config)
    report.missed(op, arguments, config, refused, stepped=True)
    missed = [m for m in report.misses() if m.op == type(op).__name__ and m.config == config]
print(json.dumps({"stored": [f.stored for f in report.certifications()],
                  "misses": sorted(repr(m) for m in missed)}))
"""


def _ptxas_stating(directory: Path, build: str | None) -> None:
    from jax._src.lib import cuda_path

    assert cuda_path is not None
    installed = shlex.quote(os.path.join(cuda_path, "bin", "ptxas"))
    stated = ("exit 1" if build is None else
              f"{installed} --version | sed '$d'; echo {shlex.quote(build)}; exit 0")
    ptxas = directory / "bin" / "ptxas"
    ptxas.parent.mkdir(parents=True, exist_ok=True)
    ptxas.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then {stated}; fi\nexec {installed} "$@"\n')
    ptxas.chmod(0o755)


@COMPILES_ON_CPU
def test_a_launchs_kernels_are_named_alike_on_every_part_of_one_generation_and_size():
    """H100 and GH200 emit identically named kernels (name digests emission, not part name/prices)."""
    from jax.experimental.mosaic.gpu import core as mgpu_core
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.lowered import kernel_calls

    spans = template.spans(640, 640, 1, causal=True)
    q = jax.ShapeDtypeStruct((1, 640, 4, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 640, 2, 128), jnp.bfloat16)

    def named(part: str):
        target = generation.gpu_target(part)
        mesh = Mesh([generation.compile_only_gpus("sm90")[0]], ("x",))
        placed = [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh, PartitionSpec()))
                  for s in (q, k, k)]
        with (generation.assumed(target), jax.sharding.use_abstract_mesh(mesh.abstract_mesh),
              mgpu_core.artificial_shared_memory_limit(target.shared_limit)):
            lowered = jax.jit(lambda q, k, v: attention_mosaic.forward(q, k, v, spans, None)).trace(
                *placed).lower()
        return sorted((c.name, c.launch) for c in kernel_calls(lowered, unrun=True))

    h100, gh200 = generation.gpu_target("NVIDIA H100 80GB HBM3"), generation.gpu_target("NVIDIA GH200 480GB")
    assert (h100.generation, h100.multiprocessors, h100.shared_limit) == (
        gh200.generation, gh200.multiprocessors, gh200.shared_limit)
    names = named("NVIDIA H100 80GB HBM3")
    assert names and all(launch for _, launch in names) and names == named("NVIDIA GH200 480GB")


@COMPILES_ON_CPU
def test_certification_multi_judge_and_concurrent_tree_refusal(tmp_path):
    """`judged_alike` compiles once across judges, and a concurrent tree refusal never poisons kernel keys."""
    from process_support import fresh

    found = fresh(JUDGED_AND_TREE, cache_dir=tmp_path / "cache")
    assert found["verdicts"][0] and set(found["verdicts"][0]) == {1} and found["verdicts"][1] == [], found
    assert found["compiles"][0] >= 1 and found["compiles"][1] == 0, found
    assert found["measured"] == [False] and found["kernels"] == [False], found
    assert found["taken"] and set(found["taken"]) == {True}, found
    assert found["requests"] == [1, 1], found


@COMPILES_ON_CPU
def test_certification_store_reuse_scope_and_invalidation(tmp_path):
    """One cold sm90 certification proves warm reuse, non-launch edit skipping, op-module edit kernel-key
    reuse, hooked-launch re-lowering without recompile, and real kernel edit invalidation."""
    from process_support import REPO_ROOT, fresh, keeping_picks

    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))

    def run(script: str = EDITED_FORWARD) -> list:
        return fresh(script, cache_dir=tmp_path / "xla", flags=keeping_picks(), source=tree,
                     variables={"XDG_CACHE_HOME": str(tmp_path / "cache")})

    def certified(found: list) -> list:
        return sorted((op, sorted(modules.items())) for op, _, modules in found)

    _, cold_compiled, *cold = run()
    assert cold and cold_compiled and not any(s for _, s, _ in cold), cold
    lowered, compiled, *warm = run()
    assert ((lowered, compiled) == ([], []) and all(s for _, s, _ in warm)
            and certified(warm) == certified(cold))
    assert run(HOOKED_FORWARD)[1]

    rungs = tree / "dew" / "training" / "rungs.py"
    rungs.write_text(rungs.read_text() + "\n# edited\n")
    lowered, compiled, *elsewhere = run()
    assert (lowered, compiled) == ([], []) and all(s for _, s, _ in elsewhere)
    assert certified(elsewhere) == certified(cold)
    lowered, compiled, *hooked = run(HOOKED_FORWARD)
    assert hooked and all(s for _, s, _ in hooked) and lowered and not compiled

    op_file = tree / "dew" / "nn" / "kernels" / "templates" / "attention_mosaic.py"
    op_file.write_text(op_file.read_text() + "\n# edited\n")
    lowered, compiled, *op_edited = run()
    assert (lowered and not compiled and all(s for _, s, _ in op_edited)
            and certified(op_edited) == certified(cold))

    scaled = tree / "dew" / "nn" / "kernels" / "templates" / "attention.py"
    scaled.write_text(scaled.read_text() + "\n_witness_logit_scale = logit_scale\n"
                      "def logit_scale(width: int, scale: float | None) -> float:\n"
                      "    return 0.5 * _witness_logit_scale(width, scale)\n")
    _, _, *changed = run()
    assert changed and not any(s for _, s, _ in changed), changed


@COMPILES_ON_CPU
def test_certification_ptxas_build_keys_and_cache(tmp_path, monkeypatch):
    """Rows 7309, 10782: verdict keys track `CUDA_ROOT`'s ptxas build (returning None when unstated) and
    invalidate cached verdicts when ptxas changes even under special characters in `CUDA_ROOT`."""
    from process_support import fresh, keeping_picks

    # JAX exports its resolved toolkit. In a child that inherited value overrides CUDA_ROOT.
    monkeypatch.delenv("MOSAIC_GPU_CUDA_ROOT", raising=False)
    root = tmp_path / "cuda"

    def key(build: str | None) -> str | None:
        _ptxas_stating(root, build)
        return fresh(VERDICT_KEYS, "sm90", variables={"CUDA_ROOT": str(root)})["sm90"]

    first, other, again, unstated = (key(b) for b in (*BUILDS, BUILDS[0], None))
    assert first is not None and other is not None and first == again != other and unstated is None

    home = tmp_path / "CUDA (13), local"
    def run():
        return fresh(EDITED_FORWARD, cache_dir=tmp_path / "xla", flags=keeping_picks(),
                     variables={"CUDA_ROOT": str(home), "XDG_CACHE_HOME": str(tmp_path / "cache")})[2:]

    _ptxas_stating(home, BUILDS[0])
    cold, warm = run(), run()
    _ptxas_stating(home, BUILDS[1])
    reassembled = run()
    assert cold and not any(s for _, s, _ in cold) and all(s for _, s, _ in warm)
    assert reassembled and not any(s for _, s, _ in reassembled)


@COMPILES_ON_CPU
def test_a_programs_launches_compile_beside_its_trace(tmp_path):
    """Rows 10802, 10834: `OuterProgram.compiled` certifies launches on `dew-certify` threads cold and
    reuses stored verdicts warm."""
    from process_support import fresh, keeping_picks

    def certified(found):
        return sorted((op, sorted(modules.items())) for op, _, _, modules in found)

    cold = fresh(CERTIFIED_PROGRAM, cache_dir=tmp_path, flags=keeping_picks())
    warm = fresh(CERTIFIED_PROGRAM, cache_dir=tmp_path, flags=keeping_picks())
    cc, wc = cold["certs"], warm["certs"]
    assert cc and not any(r for _, _, r, _ in cc) and not any(s for _, s, _, _ in cc), cc
    assert len([n for n in cold["compiled_on"] if n.startswith("dew-certify")]) == len(cc) > 0
    assert wc and all(s for _, s, _, _ in wc) and not any(r for _, _, r, _ in wc)
    assert certified(wc) == certified(cc)


@COMPILES_ON_CPU
def test_a_refusal_read_back_from_a_warm_store_and_ladder_caps(tmp_path):
    """Warm stored refusals preserve misses/models, and `MosaicBackward.ladder` drops rungs whose register
    caps or movement differ (row 8467)."""
    from process_support import fresh, keeping_picks

    cold = fresh(REFUSED_MISSES, cache_dir=tmp_path, flags=keeping_picks())
    warm = fresh(REFUSED_MISSES, cache_dir=tmp_path, flags=keeping_picks())
    assert cold["stored"] and not any(cold["stored"]) and all(warm["stored"])
    assert cold["misses"] and warm["misses"] == cold["misses"]

    # The fast form's two launches (a hook of parameters fuses none), whose 64-row dQ holds within its entry
    # share where its 128-row one moves registers.
    op, ba, derived = _gated_backward("sm90", 64, accurate=False, hooks="alibi")
    assert isinstance(derived, attention_mosaic.BackwardTiles)
    with generation.assumed("sm90"):
        config = dataclasses.replace(derived, block_q=128)
        dtype = ba.arguments["query"].dtype

        def stated(tiles):
            dq, dkv = op._launch_registers(ba, tiles)
            launches = ((tiles.dkv, dkv),) if tiles.fused else ((tiles, dq), (tiles.dkv, dkv))
            return [(m.cap(1), m.moves) for m in (
                resources.register_model(attention_mosaic.bundle_of(e, dtype), e.consumers, r,
                                         target=generation.gpu_target()) for e, r in launches)]

        assert stated(dataclasses.replace(config, block_q=64)) != stated(config)
        assert all(stated(rung) == stated(config) for rung in op.ladder(ba, config))


def test_a_launch_fits_past_the_refusal_its_store_holds_of_its_derived_config(tmp_path):
    """A launch's eligible config (`fits`) steps past a refusal of its derived config that the verdict store
    holds from an earlier start (`report.refused_before`), as that start's derivation stepped past it once
    it refused it, compiling nothing (row 6593: a warm hybrid step compiled two configs its cold start never
    certified, reading a stored refusal only as it took the launch)."""
    from dew.nn.kernels.templates import assembled, report

    op, arguments, _ = _gated_backward("sm90", 64, accurate=True)
    refused = {"kernel": ("module", assembled.Binary("kernel", "launch", 168, 0, "mosaic_gpu", spilled=64))}
    device = generation.compile_only_gpus("sm90")[0]
    with verdict_store.verdicts_kept_in(str(tmp_path)), generation.assumed("sm90"), report.certifying(device):
        target = generation.gpu_target()
        with report.refusals():
            (derived,) = op.fits(arguments, target)
            # Kept under the key its certification reads it by (`report.certified`).
            identity, kept = report._identity(op, arguments, target), report.verdict_target(device)
            stored = report._verdict_key(identity, derived, report._reversed(op),
                                         report.op_provenance(op, arguments.arguments), kept)
            verdict_store.store_verdict(kept, stored, refused)
        with report.refusals():
            stepped = op.fits(arguments, target)
            refusals = {config for config, _ in report.refusals_of(identity)}
    assert stepped and stepped != (derived,), (stepped, derived)
    assert refusals == {derived}, refusals
    assert not [each for each in report.certifications() if each.config == derived and not each.stored]


def test_a_launch_whose_store_refuses_its_last_config_records_no_step_down(tmp_path, monkeypatch):
    """A refusal the store holds of a launch's derived config, past which its derivation offers nothing
    (`fits` empty), is recorded a miss with no step-down (`report.misses`), as a certification that refused a
    launch's last config records it; one the launch steps past to a config of its own is a step-down."""
    from dew.nn.kernels.templates import assembled, report

    op, arguments, _ = _gated_backward("sm90", 64, accurate=True)
    refused = {"kernel": ("module", assembled.Binary("kernel", "launch", 168, 0, "mosaic_gpu", spilled=64))}
    device = generation.compile_only_gpus("sm90")[0]
    with verdict_store.verdicts_kept_in(str(tmp_path)), generation.assumed("sm90"), report.certifying(device):
        target = generation.gpu_target()
        with report.refusals():
            (derived,) = op.fits(arguments, target)
            identity, kept = report._identity(op, arguments, target), report.verdict_target(device)
            stored = report._verdict_key(identity, derived, report._reversed(op),
                                         report.op_provenance(op, arguments.arguments), kept)
            verdict_store.store_verdict(kept, stored, refused)
        offered = iter((derived,))
        monkeypatch.setattr(type(op), "derived", lambda self, ba, target: next(offered, None))
        with report.refusals():
            assert op.fits(arguments, target) == ()
            missed = [miss for miss in report.misses() if miss.config == derived]
    assert missed and not any(miss.stepped for miss in missed), missed
