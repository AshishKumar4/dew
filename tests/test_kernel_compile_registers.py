"""Read resource use and machine code from the Triton binaries XLA actually compiled."""

import functools

import jax
import jax.numpy as jnp
import kernel_compile as kc
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_ON_CPU

from dew.nn.kernels import compiling, sass


def _past_a_block() -> KernelCase:
    """A Triton kernel asking more shared memory than an H100's block holds: a 512-square product of 512 deep,
    each operand staged whole in four stages."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    def product(a_ref, b_ref, out_ref):
        out_ref[...] = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

    call = pl.pallas_call(product, out_shape=jax.ShapeDtypeStruct((512, 512), jnp.float32),
                          compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=4))
    square = jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)
    return KernelCase("a product past a block", lambda: (call, (square, square)))


def _shared_refusal() -> jax.errors.JaxRuntimeError:
    """XLA's refusal of `_past_a_block`'s kernel, compiled for a compile-only H100: the error as XLA raises
    it, its payloads stating what the kernel asked."""
    with pytest.raises(jax.errors.JaxRuntimeError) as refused:
        kc.lowered_for(*_past_a_block().call(), "sm90").compile()
    return refused.value


@COMPILES_ON_CPU
def test_a_triton_kernels_shared_memory_past_a_block_is_read_from_xlas_refusal_payload():
    """XLA's refusal of a Triton kernel asking more shared memory than an H100's block holds
    (`_shared_refusal`): the bytes it asked are read from the refusal's payload (`compiling.resources_asked`,
    the one reader certification, tuning and the compile-only harness take), never its message's text;
    payloads stating none are no such refusal."""
    from dew.nn.kernels import generation, targets

    refusal = _shared_refusal()
    asked = compiling.resources_asked(refusal.payloads)
    assert set(asked) == {"SHARED_MEMORY_BYTES"}, asked
    assert asked["SHARED_MEMORY_BYTES"] > targets.shared_budget(generation.gpu_target("sm90")), asked
    assert compiling.resources_asked({}) == {}


@COMPILES_ON_CPU
def test_a_blackwell_kernels_tensor_memory_past_a_block_is_recorded_as_its_typed_need():
    """The compile-only harness's record of a program XLA refuses for a kernel asking more tensor memory
    columns than a B300's block holds (Qwen3.5-27B's gated delta rule gradient, `fla_gdn.ChunkBwdDqkwg`,
    pinned to 16-wide value blocks of its 128-wide keys): the columns it asked, typed by their resource
    (`asked`, `compiling.resources_asked`, the payload certification and tuning read), its record refused and
    no error's text (row 19606: the harness read shared bytes alone and kept the refusal's message)."""
    import fla_gdn_support

    from dew.nn.kernels import chunked_launch, fla_gdn, targets

    shape = {"batch": 1, "length": 4096, "key_heads": 16, "value_heads": 48, "width": 128, "columns": 128,
             "chunk": 64}
    case = fla_gdn_support.KernelCase("qwen3.5-27b dqkwg", functools.partial(
        fla_gdn_support._case_call, fla_gdn._CHUNK_BWD_DQKWG, chunked_launch.Tiles(128, 16, 8, 1), shape,
        "bfloat16"))
    (record,) = kc.compile_kernels([case], "sm103")
    columns = targets.TARGETS["sm103"].tmem_columns
    assert set(record.get("asked", ())) == {"TENSOR_MEMORY_COLUMNS"}, record
    assert record["asked"]["TENSOR_MEMORY_COLUMNS"] > columns and "error" not in record, record
    assert kc.refused(record)


def test_a_spill_in_a_listing_is_read_to_the_role_whose_code_it_stands_in():
    """A kernel's SASS whose spills follow a producer's drop and its consumers' raise names both roles, by the
    moves' kinds."""
    spilled = ("/*0000*/ USETMAXREG.DEALLOC 0x28 ;\n/*0010*/ STL [R2], R4 ;\n"
               "/*0020*/ USETMAXREG.TRY_ALLOC 0xe8 ;\n/*0030*/ LDL R6, [R2] ;")
    assert sass.spilled_roles(spilled) == (sass.CONSUMERS, sass.PRODUCER)
    assert sass.reconfigured(spilled) == (40, 232)


def test_a_listings_faults_are_each_found_and_a_sound_loop_has_none():
    """A listing holding an elect waterfall over an R2UR, a product written to no register, and a loop writing
    a pending product's operand states the three; one whose loop waits its product states none, and a tensor
    memory load is read as one."""
    assert sass.uses_tmem("/*0000*/ LDTM.16dp256bit.x4 R4, [UR4] ;")
    assert not sass.uses_tmem("/*0000*/ FFMA R0, R1, R2, R3 ;")
    faulty = (".L_loop:\n/*0000*/ R2UR UR4, R2 ;\n/*0010*/ BRA.U.ANY `(.L_loop)` ;\n.L_mma:\n"
              "/*0020*/ HGMMA.64x64x16.F32.BF16 RZ, R4, desc[UR4] gsb0 ;\n/*0030*/ MOV R5, R0 ;\n"
              "/*0040*/ BRA `(.L_mma)` ;")
    assert len(sass.sass_findings_of(faulty)) == 3
    retired = (".L_mma:\n/*0000*/ HGMMA.64x64x16.F32.BF16 R8, R4, desc[UR4] gsb0 ;\n"
               "/*0010*/ WARPGROUP.DEPBAR.LE SB0, 0x0 ;\n/*0020*/ BRA `(.L_mma)` ;")
    assert sass.sass_findings_of(retired) == ()
