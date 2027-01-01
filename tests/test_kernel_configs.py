"""CPU first filters for the kernels: each of the fla port's declared configs, and the delta rule's and
the short conv's kernels at their training shapes, compiles for its GPU within the block's shared
memory, and the port's dots refuse mixed dtypes. None runs a kernel, so the GPU tier, whose kernel tests
are the verdict, runs none of them: the file carries no `kernel` mark."""

import functools

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import kda_training_cases
from generation_support import COMPILES_FOR_TPU
from kernel_compile import TPU_TOPOLOGIES, compile_kernels, failures

from dew.nn.kernels import compiling, generation, targets

TRITON_TARGETS = ("sm80", "sm120")
"""The GPUs the Triton kernels' compile gates take: mma.sync's two shared-memory budgets, an A100's 164 KiB
and the consumer parts' ~100 KiB (an Ada's 100 KiB the same budget an RTX PRO 6000's is, for the same
issuer)."""


TRITON_SHAPES = ("27b", "wide keys")
"""The shapes the declared configs compile at (`support.COMPILED_SHAPES`): Qwen3.5-27B's training shape, its
three value heads a key head no power of two (0.8B's and 9B's the same widths and chunk at a power of two),
and the widest keys the port takes."""


@functools.cache
def _config_cases(target: str) -> tuple:
    """Build only the selected target's real operands. Each case has its own launch name."""
    return tuple(case for case in support.kernel_cases(target) if case.name.split("/")[4] in TRITON_SHAPES)


@pytest.mark.parametrize(("target", "part"), [
    pytest.param(target, part, id=f"{target}-part{part + 1}")
    for target in TRITON_TARGETS for part in range(4)])
def test_every_declared_kernel_config_compiles_on_tritons_compiler_within_its_block(target, part):
    """Four strided batches per GPU. Compile every selected shape and dtype with XLA's CUDA backend."""
    cases = _config_cases(target)[part::4]
    found = compile_kernels(cases, target)
    assert cases and len(found) == len(cases)
    assert not (errors := failures(found)), "\n".join(errors)


# Each target and each case once.
@pytest.mark.parametrize("target, case_index", [("sm80", 1), ("sm120", 0)],
                         ids=["sm80-kda-keys-256", "sm120-kda"])
def test_kimi_delta_attentions_kernels_compile_on_tritons_compiler_within_each_gpus_block(target, case_index):
    """Every kernel of the port's forward and backward at the training shape, lowered as on the GPU and
    compiled by XLA's CUDA backend for a compile-only device on this CPU (tests/kernel_compile.py), within
    the compile bound and the block's shared memory (row 10557: each case its own pytest node)."""
    cases = list(kda_training_cases())
    assert len(cases) == 2
    found = compile_kernels([cases[case_index]], target)
    assert len(found) == 1
    assert not failures(found), "\n".join(failures(found))


def test_qwen35_27bs_gated_delta_rule_trains_on_the_port_for_a_b300_within_its_tensor_memory():
    """Qwen3.5-27B's gated delta net trained in bf16 (its 4,096-token row, 16 key heads of 48 value heads,
    each 128 wide: three value heads a key head) on the route a run choosing the port takes
    (`recurrence_chunk.chunk_gated_delta_rule` under `gated_delta_rule="fla"`), lowered as on a B300 and
    compiled by XLA's CUDA backend for a compile-only device on this CPU: it takes the port, its reverse's
    dqkwg among its launches, and every launch compiles within a block, dqkwg stepping past a config whose
    kernel XLA refuses for asking more of a B300's 512 tensor memory columns than it holds (960 at 32-wide
    value blocks, row 19543) as past a block's shared memory, where the route refused the port and its
    program refused to compile."""
    from dew.nn.kernels import recurrence_chunk

    def call():
        bf16 = jnp.bfloat16
        keys = jax.ShapeDtypeStruct((1, 4096, 16, 128), bf16)
        values = jax.ShapeDtypeStruct((1, 4096, 48, 128), bf16)
        gates = jax.ShapeDtypeStruct((1, 4096, 48), jnp.float32)

        def grads(q, k, v, g, beta):
            def loss(*operands):
                out, final = recurrence_chunk.chunk_gated_delta_rule(*operands)
                return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)
            with generation.chosen(gated_delta_rule="fla"):
                return jax.grad(loss, argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)

        return grads, (keys, keys, values, gates, gates.update(dtype=bf16))

    found = compile_kernels([support.KernelCase("gdn 27b training", call)], "sm103")
    assert len(found) == 1 and not failures(found), "\n".join(failures(found))
    assert any(name.startswith("fla_chunk_bwd_dqkwg") for name in found[0]["launches"]), found[0]["launches"]


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("tpu", sorted(TPU_TOPOLOGIES))
def test_a_compile_only_tpu_is_its_generations_target_and_holds_its_stated_vmem(tpu):
    """Each TPU generation Dew states a compile-only topology of (`GpuTarget.compile_topology`): libtpu's
    devices of it resolve to that generation's target, a TPU's (a TPU7x's kind, 'TPU7x', among them), and its
    stated VMEM is what libtpu holds a Mosaic kernel to: pipelined blocks within its scoped limit compile and
    past it are refused, a scratch within its VMEM compiles and past it is refused (row 9026)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_tpus

    device = compile_only_tpus(TPU_TOPOLOGIES[tpu])[0]
    target = generation.gpu_target(device.device_kind)
    assert (target.generation, targets.tpu(target)) == (tpu, True), device.device_kind
    placed = NamedSharding(Mesh(np.array([device]), ("x",)), PartitionSpec())

    def compiles(rows: int, **options) -> bool:
        scratch = options.pop("scratch", None)

        def kernel(x_ref, o_ref, *scratches):
            for held in scratches:
                held[...] = jnp.zeros(held.shape, held.dtype)
            o_ref[...] = x_ref[...] + sum(jnp.sum(held[...], axis=0, keepdims=True) for held in scratches)

        shape = (8, 128) if scratch else (rows, 128)
        call = pl.pallas_call(
            kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            scratch_shapes=[pltpu.VMEM((scratch, 128), jnp.float32)] if scratch else [],
            **({} if scratch else {"grid": (1,), "in_specs": [pl.BlockSpec(shape, lambda i: (0, 0))],
                                   "out_specs": pl.BlockSpec(shape, lambda i: (0, 0))}),
            compiler_params=pltpu.CompilerParams(**options))
        operand = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=placed)
        try:
            jax.jit(call).trace(operand).lower(lowering_platforms=("tpu",)).compile()
        except jax.errors.JaxRuntimeError:
            return False
        return True

    # A block's pipeline holds two buffers of it in the scoped limit: 0.8 and 1.5 of it held.
    row_bytes = 128 * 4
    assert compiles(int(0.4 * target.scoped_vmem) // row_bytes)
    assert not compiles(int(0.75 * target.scoped_vmem) // row_bytes)
    unbounded = {"vmem_limit_bytes": 4 * 2 ** 30}
    assert compiles(0, scratch=(target.vmem_bytes - 8 * 2 ** 20) // row_bytes, **unbounded)
    assert not compiles(0, scratch=(target.vmem_bytes + 2 * 2 ** 20) // row_bytes, **unbounded)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_a_program_past_its_devices_memory_is_refused_as_such_in_a_process_of_another_platforms():
    """A program for a v5e that sorts 64 GiB, past its memory, compiled in a process of the CPU's: libtpu's
    refusal, a RESOURCE_EXHAUSTED that states no cause, is one for its device's memory
    (`compiling.OutOfDeviceMemory`), read from the program's own devices (row 20071: from the platform of
    whoever met it, a server's prefill refused so on a mesh of another platform's stopped the server). A
    smaller one compiles."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_tpus

    device = compile_only_tpus(TPU_TOPOLOGIES["v5e"])[0]
    placed = NamedSharding(Mesh(np.array([device]), ("x",)), PartitionSpec())

    def compiled(rows: int) -> jax.stages.Compiled:
        def program(x):
            held = jnp.sort(jnp.outer(x, x), axis=0)
            return jnp.vdot(held, held[::-1])

        operand = jax.ShapeDtypeStruct((rows,), jnp.float32, sharding=placed)
        lowered = jax.jit(program).trace(operand).lower(lowering_platforms=("tpu",))
        return compiling.xla_compiled(lowered, None)

    assert compiled(1 << 10).memory_analysis().temp_size_in_bytes > 0
    with pytest.raises(compiling.OutOfDeviceMemory) as refused:
        compiled(1 << 17)
    assert refused.value.error_code_string == "RESOURCE_EXHAUSTED"


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_splash_compiles_for_a_v5e_with_libtpu():
    """Dew's splash path, forward and backward, compiled by libtpu for a compile-only v5e on this CPU
    (tests/kernel_compile.py): within the v5e's scoped VMEM, as the blocks splash takes are sized
    (`dew.nn.kernels.splash.block_sizes`)."""
    from kernel_compile import compile_tpu_kernels

    from dew.nn.attention import resolve_implementation, scaled_dot_product_attention

    # A vector of valid keys fits. Query-dependent slots would expand either spelling to a
    # 32 GiB mask on a 16 GiB device, so the softcapped call needs the blockwise walk.
    length = 131072
    query = jax.ShapeDtypeStruct((2, length, 2, 64), jnp.bfloat16)
    valid = jax.ShapeDtypeStruct(query.shape[:2], bool)
    mask = jax.ShapeDtypeStruct((2, 1, 1, length), bool)
    slots = jax.ShapeDtypeStruct(query.shape[:2], jnp.int32)

    def route(**visibility):
        return resolve_implementation("auto", query, query, softcap=1.0, causal=True,
                                      published=False, **visibility).kernel

    gate = jax.ShapeDtypeStruct((2, 1, length, 1), bool)
    runs = jax.ShapeDtypeStruct((2, length, 1, 2), jnp.int32)
    with generation.assumed(generation.gpu_target("v5e").replace(memory=16 << 30)):
        columns = jax.ShapeDtypeStruct((1, 2, 1, length), bool)
        for given in ({"mask": mask}, {"key_valid": valid}, {"key_valid": valid, "mask": gate},
                      {"mask": columns}):
            assert route(**given) == "tpu"
            assert route(query_slots=slots, **given) == "blockwise"
            assert route(key_runs=runs, **given) == "blockwise"

        # Each score plane fits alone, all eight together need 32 GiB of booleans.
        length = 65536
        query = jax.ShapeDtypeStruct((1, length, 8, 64), jnp.bfloat16)
        columns = jax.ShapeDtypeStruct((1, 8, 1, length), bool)
        assert route(mask=columns) == "tpu"
        slots = jax.ShapeDtypeStruct(query.shape[:2], jnp.int32)
        assert route(mask=columns, query_slots=slots) == "blockwise"

    def call(masked=False):
        def step(query, key, value, valid=None, columns=None):
            def loss(q, k, v):
                result = scaled_dot_product_attention(q, k, v, implementation="tpu", causal=True,
                                                      key_valid=valid, mask=columns)
                return result.astype(jnp.float32).sum()
            return jax.grad(loss, argnums=(0, 1, 2))(query, key, value)

        shape = jax.ShapeDtypeStruct((2 if masked else 1, 2048, 4, 128), jnp.float32)
        keys = (jax.ShapeDtypeStruct(shape.shape[:2], bool),
                jax.ShapeDtypeStruct((1, 4, 1, 2048), bool)) if masked else ()
        return step, (shape, shape, shape, *keys)

    found = compile_tpu_kernels([support.KernelCase("splash fp32", call),
                                 support.KernelCase("splash key validity", lambda: call(masked=True))], "v5e")
    assert not [record for record in found if "error" in record], found
