"""Output hooks fused into Mosaic forward's epilogue: chunked vs whole-width gates, nested epilogue register
liveness, context-keyed caching without tracer leaks, single-trace sharing, and batch-sharded XLA hooks."""

import jax
import jax.extend.core
import jax.numpy as jnp
import pytest
from generation_support import INTERPRETS
from jax.core import Tracer
from reference_error import assert_as_exact

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_mosaic_registers as registers,
    resources,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

SEEDS = 8
UNSPLIT = {"sm90": attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma")}


def _gate(out, gate):
    return out * jax.nn.sigmoid(gate)


def _wide(queries: int, width: int):
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        shapes = ((1, queries, 2, width), (1, queries, 1, width),
                  (1, queries, 1, width), (1, queries, 2, width))
        return tuple(jax.random.normal(stream, shape, jnp.float32).astype(jnp.bfloat16)
                     for stream, shape in zip(streams, shapes, strict=True))

    return draw


@INTERPRETS
def test_a_wide_gated_launch_is_on_par_with_its_16_bit_gate_interpreted():
    """Chunked, whole-width, width/rows-reading, and tile-specific bf16 gates 256-wide hold Check 1."""
    queries, width = 128, 256
    spans = template.spans(queries, queries, 1, causal=True)
    device_hooks = (
        ("sm90", ("pointwise", "whole-width", "width-reading", "rows-reading",
                  "entrywise-at-its-tile-alone")),
        ("sm80", ("pointwise", "whole-width")),
    )
    arm_keys = tuple(f"{dev}-{hk}" for dev, hks in device_hooks for hk in hks)

    def hooked(hook: str, gate):
        if hook == "pointwise":
            return template.Hooks(output=Hook(_gate, (Side(gate, template.Kind.OUTPUT),)))
        if hook == "width-reading":
            return template.Hooks(output=Hook(
                lambda out, g: out * jax.nn.sigmoid(g) * (out.shape[-1] / width),
                (Side(gate, template.Kind.OUTPUT),)))
        if hook == "rows-reading":
            return template.Hooks(output=Hook(
                lambda out, g: out * jax.nn.sigmoid(g) * (
                    out.shape[-1] / width if out.shape[0] >= 64 else 1.0),
                (Side(gate, template.Kind.OUTPUT),)))
        if hook == "entrywise-at-its-tile-alone":
            def tiled(out, g):
                gated = out * jax.nn.sigmoid(g)
                return gated.T.reshape(gated.shape) if out.shape[0] == 8 else gated

            return template.Hooks(output=Hook(tiled, (Side(gate, template.Kind.OUTPUT),)))
        return template.Hooks(output=Hook(lambda out, g: out * jax.nn.sigmoid(g.reshape((-1, width))),
                                          (Side(gate, template.Kind.OUTPUT),)))

    def ours(query, key, value, gate):
        found = {}
        for device, hooks in device_hooks:
            for hook in hooks:
                pins = ({attention_mosaic.MosaicForward: UNSPLIT[device]}
                        if hook != "whole-width" and device in UNSPLIT else {})
                with generation.assumed(device, interpreted=True), tuning.pinned(pins):
                    found[f"{device}-{hook}"] = attention_mosaic.forward(
                        query, key, value, spans, hooked(hook, gate), interpret=True)
        return found

    def reference(query, key, value, gate):
        gated_ref = template.Hooks(output=Hook(_gate, (Side(gate, template.Kind.OUTPUT),)))
        return dict.fromkeys(arm_keys, template.reference(query, key, value, spans, gated_ref))

    assert_as_exact(jax.jit(ours), jax.jit(reference), _wide(queries, width),
                    "mosaic forward bf16 gates 256 wide on sm90 and sm80", seeds=SEEDS)


class _Box:
    def __init__(self, bias):
        self.bias = bias


def test_epilogue_register_liveness():
    """Nested epilogue and prologue register liveness follow last uses across branches and helpers."""
    cfg = UNSPLIT["sm90"]
    with generation.assumed("sm90"):
        family = attention_mosaic_program.bundle_of(cfg, jnp.bfloat16)
    rows, width = cfg.block_q, 256
    carried = [(rows, width, jnp.float32)]

    def price(hook):
        plan = attention_mosaic_program.forward_block_plan(
            width, None, jnp.bfloat16, has_output_mod=True, training=False, output=(hook, (), ()), rows=rows)
        return registers._epilogue_registers(family, carried, rows, width, jnp.bfloat16,
                                             residuals=False, plan=plan), plan

    def chain(x):
        for _ in range(6):
            x = jnp.sin(jnp.cos(x))
        return x

    @jax.jit
    def siblings(x):
        a, b, c, d = jnp.abs(x), -x, jnp.sin(x), jnp.cos(x)
        return ((a + b) + (c + d)).astype(jnp.float32)

    def branched(x):
        return jnp.abs(x) + siblings(x.astype(jnp.bfloat16))

    serial, plan = price(chain)
    parallel, _ = price(branched)
    chunk = plan.epilogue_chunk(family, width, jnp.bfloat16, rows=rows)

    def required(*dtypes):
        return (resources.live_registers(family, carried, [(rows, chunk, dt) for dt in dtypes])
                + 2 * family.row_registers(rows, jnp.float32))

    assert serial == price(jnp.sin)[0] == required(jnp.float32, jnp.float32)
    assert parallel == required(jnp.float32, *([jnp.bfloat16] * 5)) > serial
    assert price(lambda x: jax.lax.cond(x.shape[0] == rows, jnp.sin, branched, x))[0] == serial

    def first_branch(x, choose):
        return jax.lax.cond(choose > 0, lambda y: (jnp.sin(y), branched(y)),
                            lambda y: (jnp.cos(y), y), x)[0]

    plan_f = attention_mosaic_program.forward_block_plan(
        width, None, jnp.bfloat16, has_output_mod=True, training=False,
        output=(first_branch, (template.Kind.HEAD,), ("float32",)), rows=rows)
    assert registers._epilogue_registers(family, carried, rows, width, jnp.bfloat16,
                                         residuals=False, plan=plan_f) == serial

    def prologue(q, positions):
        return siblings(q.astype(jnp.bfloat16)) + positions.astype(jnp.float32)

    assert registers.prologue_registers(family, rows, width, jnp.float32, prologue, (), (), ()) == (
        resources.live_registers(family, [], [(rows, width, jnp.bfloat16)] * 5 + [(rows, 1, jnp.float32)]))


def test_epilogue_caching_and_sharded_xla_hook():
    """Numerics-keyed cache, no tracer leaks, single-trace reuse, and collective-free sharded XLA hook."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device
    from sharded import collectives

    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import ACCURATE

    cfg = UNSPLIT["sm90"]
    tile = (64, 128)
    ones = jnp.ones(tile, jnp.float32)

    def num_scaled(out):
        return out * (2.0 if generation.numerics().forms == "accurate" else 3.0)

    default = attention_mosaic_program.entrywise_hook(num_scaled, (), (), tile)
    with run_precision(ACCURATE):
        accurate = attention_mosaic_program.entrywise_hook(num_scaled, (), (), tile)
    assert float(jax.extend.core.jaxpr_as_fun(default)(ones)[0][0, 0]) == 3.0
    assert float(jax.extend.core.jaxpr_as_fun(accurate)(ones)[0][0, 0]) == 2.0

    for kind in ("default", "attr"):
        @jax.jit
        def traced(bias, kind=kind):
            if kind == "default":
                def gate(out, *, bias=bias):
                    return out + bias
            else:
                holder = _Box(bias)

                def gate(out, *, box=holder):
                    return out + box.bias

            attention_mosaic_program.entrywise_hook(gate, (), (), tile)
            return bias

        traced(jnp.float32(1.0))
    for held in attention_mosaic_program._ENTRYWISE.values():
        prog = held[0]
        assert not any(isinstance(c, Tracer) for c in (() if prog is None else prog.consts))

    # One trace shared across pricing and emission; fresh outside a call.
    def make_centred(axis: int = -1):
        return lambda out, gate: _gate(out, gate) - jnp.mean(out, axis=axis, keepdims=True)

    spans_64 = template.spans(128, 128, 1, causal=True)
    seen_tiles = []

    def counted(out, gate):
        seen_tiles.append(out.shape)
        return make_centred()(out, gate)

    def run_counted(q, k, v, g):
        hooks = template.Hooks(output=Hook(counted, (Side(g, template.Kind.OUTPUT),)))
        with (generation.assumed("sm90", interpreted=True),
              tuning.pinned({attention_mosaic.MosaicForward: cfg})):
            return attention_mosaic.forward(q, k, v, spans_64, hooks, interpret=True)

    jax.jit(run_counted).trace(*_wide(128, 64)(0))
    assert seen_tiles.count((64, 64)) == 1, seen_tiles
    hook = make_centred()
    apart = [attention_mosaic_program.output_program(hook, (template.Kind.OUTPUT,), ("bfloat16",), (64, 64))
             for _ in range(2)]
    assert apart[0] is not apart[1]

    # Batch-sharded XLA output hook emits zero collectives.
    def xla_gated(out, gate):
        return template.output_hooked_rows(out, _gate, (Side(gate, template.Kind.OUTPUT),))

    def xla_step(out, gate):
        return jax.grad(lambda o, g: xla_gated(o, g).sum(), argnums=(0, 1))(out, gate)

    shape = (2, 64, 4, 32)
    mesh = _device("sm90", (("data", 2),))
    placed = [jax.ShapeDtypeStruct(
        shape, jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("data")))] * 2
    with generation.assumed("sm90"), jax.set_mesh(mesh):
        for fn in (xla_gated, xla_step):
            assert not collectives(jax.jit(fn).lower(*placed).compile())
    out_v, gate_v = (jax.random.normal(jax.random.key(seed), shape) for seed in (0, 1))
    assert (xla_gated(out_v, gate_v) == out_v * jax.nn.sigmoid(gate_v)).all()
