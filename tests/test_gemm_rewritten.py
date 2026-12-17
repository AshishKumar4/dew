"""A GEMM prologue rewritten in shared memory behind its loads (`mosaic.Family.rewrite_producer`,
`ring_family.RingFamily.persist`'s `prepared`, `rings.loads_rewritten`), read as a plain product's."""

import json

from generation_support import COMPILES_ON_CPU, INTERPRETS
from process_support import fresh

ARM = """
import functools, hashlib, json, sys
import jax, jax.numpy as jnp, numpy as np
from dew.nn.kernels import generation, grouped_launch
from dew.nn.kernels.templates import mosaic_sm90
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

mosaic_sm90.Wgmma.rewrite_producer = 120 if sys.argv[1] == "rewritten" else None


def wide(x):
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def normed(x, mean_square, weight):
    return (wide(x) * jax.lax.rsqrt(mean_square)[:, None] * weight[None, :]).astype(x.dtype)


def gated(gate, up):
    return (wide(jax.nn.silu(wide(gate)).astype(gate.dtype)) * wide(up)).astype(gate.dtype)


def drawn(rng, rows, depth, padded, width, groups):
    # A call's rows, its gate's up rows, its matrices, row mean squares and depth weight at `depth`, each
    # zero past it to `padded` (an aligned launch's padding), and its depth's 0/1 vector.
    def padding(array, axis):
        widths = [(0, 0)] * array.ndim
        widths[axis] = (0, padded - depth)
        return jnp.pad(array, widths)

    x, up = (padding(jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16), 1) for _ in range(2))
    w = padding(jnp.asarray(rng.normal(size=(groups, depth, width)) / np.sqrt(depth), jnp.bfloat16), 1)
    weight = padding(jnp.asarray(rng.normal(size=(depth,)), jnp.float32), 0)
    mean_square = jnp.asarray(rng.uniform(0.5, 2.0, size=(rows,)), jnp.float32)
    return x, up, w, mean_square, weight, (jnp.arange(padded) < depth).astype(jnp.float32)


rows, width = 256, 256
rng = np.random.default_rng(2026)
tiles = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family="wgmma")
# Dense at 320 deep (five steps); over two groups of 100 and 156 rows at 200 deep, padded to 256 and its
# prologue the depth-masked one an aligned launch binds (`MosaicGmm._aligned`, `mosaic_gpu.depth_masked`).
calls = {"dense": ([rows], 320, 320, True), "ragged rows and depth": ([100, rows - 100], 200, 256, False)}
found = {}
with generation.assumed("sm90"):
    for call, (sizes, depth, padded, dense) in calls.items():
        x, up, w, mean_square, weight, valid = drawn(rng, rows, depth, padded, width, len(sizes))
        hooks = {"normed": (normed, (mean_square, weight), (("rows",), ("depth",))),
                 "gated": (gated, (up,), (("rows", "depth"),))}
        for name, (prologue, operands, axes) in hooks.items():
            if not dense:
                prologue = functools.partial(mosaic_gpu.depth_masked, prologue)
                operands, axes = (*operands, valid), (*axes, ("depth",))
            out = mosaic_gpu.gmm(x, w, jnp.asarray(sizes, jnp.int32), tiles=tiles, transpose_rhs=False,
                                 out_dtype=jnp.bfloat16, multiprocessors=4,
                                 interpret=grouped_launch.INTERPRETED, dense=dense, prologue=prologue,
                                 prologue_operands=operands, prologue_axes=axes)
            digest = hashlib.sha256(np.asarray(out, np.float32).tobytes()).hexdigest()
            rewritten = mosaic_gpu.prologue_rewritten(mosaic_sm90.WGMMA, prologue)
            found[f"{name} {call}"] = {"digest": digest, "rewritten": rewritten}
print(json.dumps(found))
"""
"""One arm of the `mosaic_sm90.Wgmma.rewrite_producer` witness, run in a fresh interpreter so no launch
traced under the other arm's setting is reused; each prologue product's digest and its route."""


@INTERPRETS
def test_a_prologue_rewritten_in_shared_memory_is_bitwise_its_register_operand_products():
    """`mosaic_gpu.depth_masked` binding a 200-deep prologue padded to 256 as an aligned launch does,
    over groups of 100 and 156 rows sharing a tile; 320 deep ends mid-ring; normed and gated prologues."""
    rewritten = fresh(ARM, "rewritten")
    registers = fresh(ARM, "registers")
    assert all(each["rewritten"] for each in rewritten.values()), rewritten
    assert not any(each["rewritten"] for each in registers.values()), registers
    assert ({name: each["digest"] for name, each in rewritten.items()}
            == {name: each["digest"] for name, each in registers.items()}), json.dumps([rewritten, registers])


LOWERED = """
import json, re, sys
sys.path[:0] = ["tests"]
import jax, jax.numpy as jnp
from kernel_compile import lowered_for
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates import assembled, compiling, mosaic_sm90, refusals, report, sass
from dew.nn.kernels.templates.hooks import Hook, Side

mosaic_sm90.Wgmma.rewrite_producer = 120


def normed(x, mean_square, weight):
    return (x.astype(jnp.float32) * jax.lax.rsqrt(mean_square)[:, None] * weight[None, :]).astype(x.dtype)


specs = (jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16), jax.ShapeDtypeStruct((4096, 6144), jnp.bfloat16),
         jax.ShapeDtypeStruct((4096,), jnp.float32), jax.ShapeDtypeStruct((4096,), jnp.float32))


def call(x, w, ms, g):
    with generation.chosen(grouped_matmul="mosaic"):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16,
                         prologue=Hook(normed, (Side(ms, ("rows",)), Side(g, ("depth",)))))


with generation.assumed("sm90"), refusals.scope():
    compiled = compiling.xla_compiled(lowered_for(jax.jit(call), specs, "sm90"), None)
found = []
for binary, elf in assembled.carried_entries(assembled.executable_thunks(compiled)):
    listing = sass.sass_listing(elf) or ""
    found.append({"kernel": binary.kernel, "spilled": binary.spilled, "threads": binary.threads,
                  "products": sorted({re.sub(r"^.*?(HGMMA\\S*) (\\S+), (\\S+),.*$", r"\\1 \\3", line)
                                      for line in listing.splitlines() if "HGMMA" in line})})
print(json.dumps(found))
"""
"""Llama-3-8B's qkv projection, its norm prologue rewritten by `mosaic_sm90.Wgmma.rewrite_producer`,
lowered for compile-only H100 at the derived tile; HGMMAs by left operand (register or descriptor)."""


@COMPILES_ON_CPU
def test_a_rewritten_prologues_launch_holds_within_an_h100s_registers():
    """Llama-3-8B's qkv projection (4096 x 4096 -> 6144, bf16), its norm's apply in the prologue.
    384 threads = producer + two consumer warpgroups; SS MMAs: left operand from shared memory, not RS."""
    (kernel,) = [each for each in fresh(LOWERED) if each["kernel"].startswith("dew_gmm")]
    assert kernel["threads"] == 384 and not kernel["spilled"], kernel
    forms = kernel["products"]
    assert forms and all(form.split()[1].startswith("gdesc") for form in forms), kernel

