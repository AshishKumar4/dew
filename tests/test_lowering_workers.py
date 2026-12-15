"""Certification's Mosaic GPU lowerings made by processes of their own (`lowering_workers`): a block
certifying launches beside its trace ships them to lowering workers, and its certification of each reads every
kernel they lowered, lowering none of them again under the interpreter lock its trace runs under."""

import collections

import jax
import jax.numpy as jnp
import kernel_compile as kc
from generation_support import COMPILES_ON_CPU

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates import report


@COMPILES_ON_CPU
def test_a_block_certifying_launches_beside_its_trace_reads_each_kernel_its_lowering_workers_lowered():
    """A grouped up and down projection's gradient, certified beside its trace on a compile-only sm90: its
    block asks for six launches, ships those past its first few to processes of their own, and reads every
    kernel they lowered, lowering none again (a cold sm103 step lowered each launch here, 57 s of its 171 s,
    its trace waiting 23 s on them)."""
    def loss(lhs, up, down, sizes):
        hidden = gemm.gemm(lhs, up, sizes, out_dtype=jnp.bfloat16)
        return gemm.gemm(hidden, down, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

    mesh = kc._device("sm90")
    placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    operands = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=placed) for shape, dtype in (
        ((4096, 2048), jnp.bfloat16), ((8, 2048, 1024), jnp.bfloat16), ((8, 1024, 2048), jnp.bfloat16),
        ((8,), jnp.int32)))
    told: collections.Counter = collections.Counter()

    def heard(event, *args, **kwargs):
        if event.startswith(("/dew/mosaic_gpu/workers/", "/dew/mosaic_gpu/lowerings/")):
            told[event.rsplit("/", 2)[-2] + "/" + event.rsplit("/", 1)[-1]] += 1

    jax.monitoring.register_event_listener(heard)
    try:
        with (generation.chosen(grouped_matmul="mosaic"), kc.compiling_for("sm90", mesh),
              report.certifying(mesh.devices.flat[0]), report.certifying_aside()):
            jax.jit(jax.grad(loss, argnums=(0, 1, 2))).trace(*operands)
    finally:
        jax.monitoring.unregister_event_listener(heard)
    # Lowered by its workers, or read by them where they or another process lowered it before.
    assert told["workers/shipped"] >= 2 and told["workers/lowered"] + told["workers/read"] >= 2, told
    assert not (told["workers/failed"] or told["workers/unshipped"] or told["lowerings/unshared"]), told
