"""The attention template's launches certified before their programs compile (`report.certified`): a
refused backward taking another route; a launch's kernels named alike on every part of a generation and
size, certified once a machine, its stored verdict read where its ptxas build assembles and in a tree edited
outside its kernels; a program's launches compiled beside its trace; a refused launch stating its model;
a spilling ladder certifying its ends; a start running the kernels its launches certified. Split from
tests/test_attention_mosaic_compile.py, whose length passed SLOP009's."""

import dataclasses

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
def test_a_launch_is_certified_once_a_machine(tmp_path):
    """A launch certified by one process (`report.certified`: compiled alone, its verdict stored with the
    kernel picks) is certified in the next on the same machine by its stored verdict, nothing compiled, the
    same kernels by module: a warm start pays nothing to certify."""
    from process_support import fresh, keeping_picks

    def certified(found: list) -> list:
        return sorted((op, sorted(modules.items())) for op, _, modules in found)

    cold = fresh(CERTIFIED_FORWARD, cache_dir=tmp_path, flags=keeping_picks())
    warm = fresh(CERTIFIED_FORWARD, cache_dir=tmp_path, flags=keeping_picks())
    assert cold and not any(stored for _, stored, _ in cold), cold
    assert all(stored for _, stored, _ in warm), warm
    assert certified(warm) == certified(cold)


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
    import shutil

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


