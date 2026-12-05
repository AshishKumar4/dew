"""A GEMM prologue rewritten in shared memory by its family's producer warpgroup behind its loads
(`mosaic.Family.rewrite_producer`, `ring_family.RingFamily.persist`'s `prepared`, `rings.loads_rewritten`),
its products reading the stage as a plain product's: bitwise the register-operand path's, and within an
H100's resources."""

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
"""One arm of the witness in a fresh interpreter (argv[1]: 'rewritten' or 'registers'): the wgmma family's
producer rewriting the stage or not, set before anything traces, so no launch traced under the other arm's
family is reused; a normed and a gated prologue's interpreted products' digests, dense, and over two groups
whose first ends mid-tile at a depth whose last step is part padding, and the route each took."""


@INTERPRETS
def test_a_prologue_rewritten_in_shared_memory_is_bitwise_its_register_operand_products():
    """An interpreted H100 product of 256 rows and 256 columns at the cooperative 128 x 128 x 64 tile over
    three stages: dense, 320 deep (five steps, the last not a whole ring's turn), and over two groups of 100
    and 156 rows (a tile holding both groups' rows) 200 deep, padded to 256 with its prologue depth-masked as
    an aligned launch binds it (`mosaic_gpu.depth_masked`), each with a normed prologue (row and depth
    vectors) and a gated one (a rows-by-depth side streamed beside the rows): its stage rewritten by the
    producer behind its loads and read by the products from shared memory is bitwise the products taking
    the prologue's value from their registers, the route each took the one its arm states."""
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
from dew.nn.kernels.templates import assembled, compiling, mosaic_sm90, report, sass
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


with generation.assumed("sm90"), report.refusals():
    compiled = compiling.xla_compiled(lowered_for(jax.jit(call), specs, "sm90"), None)
found = []
for binary, elf in assembled.carried_entries(assembled.executable_thunks(compiled)):
    listing = sass.sass_listing(elf) or ""
    found.append({"kernel": binary.kernel, "spilled": binary.spilled, "threads": binary.threads,
                  "products": sorted({re.sub(r"^.*?(HGMMA\\S*) (\\S+), (\\S+),.*$", r"\\1 \\3", line)
                                      for line in listing.splitlines() if "HGMMA" in line})})
print(json.dumps(found))
"""
"""Llama-3-8B's qkv projection with its norm in its prologue rewritten by the producer, lowered for a
compile-only H100 at the derived tile: each kernel's spills, threads, and its warpgroup MMAs' forms by
their left operand (a register's or a descriptor's)."""


@COMPILES_ON_CPU
def test_a_rewritten_prologues_launch_holds_within_an_h100s_registers():
    """Llama-3-8B's qkv projection (4096 x 4096 -> 6144, bf16) with its norm's apply in its prologue
    rewritten by the producer, compiled for an H100 at its derived tile: its launch runs no warpgroup beyond
    its producer and two consumers (384 threads), spills nothing, and its warpgroup MMAs read their left
    operand from shared memory (SS: a descriptor where the register operand form, RS, names a register)."""
    (kernel,) = [each for each in fresh(LOWERED) if each["kernel"].startswith("dew_gmm")]
    assert kernel["threads"] == 384 and not kernel["spilled"], kernel
    forms = kernel["products"]
    assert forms and all(form.split()[1].startswith("gdesc") for form in forms), kernel

