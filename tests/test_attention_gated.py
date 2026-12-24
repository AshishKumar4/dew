"""Output hooks fused into Mosaic forward's epilogue: chunked vs whole-width gates, nested epilogue register
liveness, context-keyed caching without tracer leaks, single-trace sharing, and batch-sharded XLA hooks."""

import dataclasses
import gc
import weakref

import jax
import jax.extend.core
import jax.numpy as jnp
import pytest
from generation_support import INTERPRETS
from jax.core import Tracer
from reference_error import assert_as_exact
from test_attention_mosaic import SEEDS, _drawn, _pinned

from dew.nn.kernels import generation, tuning, tuning_evidence
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_program,
    attention_mosaic_registers as registers,
    resources,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

UNSPLIT = {"sm90": attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma")}


def _gate(out, gate):
    return out * jax.nn.sigmoid(gate)


@INTERPRETS
def test_a_wide_gated_launch_is_on_par_with_its_16_bit_gate_interpreted():
    """Chunked, whole-width, width/rows-reading, and tile-specific bf16 gates 256-wide hold Check 1."""
    queries, width = 128, 256
    spans = template.spans(queries, queries, 1, causal=True)
    def tiled(out, g):
        gated = _gate(out, g)
        return gated.T.reshape(gated.shape) if out.shape[0] == 8 else gated

    hooks_by_name = {
        "pointwise": _gate,
        "width-reading": lambda out, g: _gate(out, g) * (out.shape[-1] / width),
        "rows-reading": lambda o, g: _gate(o, g) * (o.shape[-1] / width if o.shape[0] >= 64 else 1.0),
        "entrywise-at-its-tile-alone": tiled,
        "whole-width": lambda out, g: _gate(out, g.reshape((-1, width))),
    }

    def hooked(hook, gate):
        return template.Hooks(output=Hook(hook, (Side(gate, template.Kind.OUTPUT),)))

    arms = {(device, name): fn for name, fn in hooks_by_name.items()
            for device in (("sm90", "sm80") if name in {"pointwise", "whole-width"} else ("sm90",))}

    def ours(query, key, value, gate):
        found = {}
        for (device, name), hook in arms.items():
            pin = None if name == "whole-width" else UNSPLIT.get(device)
            with generation.assumed(device, interpreted=True), _pinned(pin):
                found[device, name] = attention_mosaic.forward(
                    query, key, value, spans, hooked(hook, gate), interpret=True)
        return found

    def reference(query, key, value, gate):
        return dict.fromkeys(arms, template.reference(query, key, value, spans, hooked(_gate, gate)))

    assert_as_exact(jax.jit(ours), jax.jit(reference), _drawn((1, queries, 2, 1), jnp.bfloat16, width),
                    "mosaic forward bf16 gates 256 wide on sm90 and sm80", seeds=SEEDS)


class _Box:
    def __init__(self, bias):
        self.bias = bias


def _held_picks(monkeypatch, tmp_path, ba, picks: dict) -> None:
    """`picks`, each GPU model's timings, the ones tokamax's cache holds for `ba` for this test alone, every
    other model none, and no store read (each at `tmp_path`, empty)."""
    from dew import _cache

    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    for kind in {jax.devices("cpu")[0].device_kind, *picks}:
        cache = ba.op.get_autotuning_cache(kind)
        if kind in picks:
            monkeypatch.setitem(cache, ba.autotuning_cache_key, picks[kind])
        else:
            monkeypatch.delitem(cache, ba.autotuning_cache_key, raising=False)


def test_epilogue_register_liveness(tmp_path, monkeypatch, without_deterministic_ops):
    """Nested epilogue and prologue register liveness follow last uses across branches and helpers."""
    from test_tuning_store import _timed

    cfg = UNSPLIT["sm90"]

    # Only a live 64-row hook can keep this tile in registers. Its persisted digest
    # alone has no executable epilogue to slice.
    def gated(out, side):
        return out * jnp.tanh(side) if out.shape[0] == 64 else out.T.reshape(out.shape) + side

    q = jnp.zeros((1, 128, 2, 256), jnp.bfloat16)
    k, spans = q[:, :, :1], template.spans(128, 128, 1, causal=True)
    hooks = template.Hooks(output=Hook(gated, (Side(q, template.Kind.OUTPUT),)))
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    target = generation.gpu_target("sm90")
    with generation.assumed(target), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
        family = attention_mosaic_program.bundle_of(cfg, jnp.bfloat16)
        op, bound = attention_mosaic.bind_forward(q, k, k, spans, hooks, scale=None, natural=False,
                                                  residuals=template.Kept.NONE, in_key=False)
        # A config of the launch's own with a whole-width epilogue, whichever its pricing derives.
        whole = next(c for c in sorted(bound.autotuning_configs, key=repr) if c.columns is None)
        keyed = op.keyed(bound)
        program = tuning_evidence.fingerprint(tuning_evidence.candidate(op, keyed, whole))
        timing = dataclasses.replace(_timed(1.0), metadata={"program": program})
        _held_picks(monkeypatch, tmp_path, keyed, {target.device_kind: tuning.Timings({whole: timing})})
        assert tuning._pick(op, keyed).fastest_config == whole
    # A plan reads the pick before its launch's map, under a mesh whose axis is automatic.
    split = jax.sharding.AbstractMesh((2,), ("tensor",), axis_types=(jax.sharding.AxisType.Auto,))
    with generation.assumed(target), jax.sharding.use_abstract_mesh(generation.gpu_mesh(split, target)):
        assert tuning._pick(op, keyed).fastest_config == whole

    rows, width = cfg.block_q, 256
    carried = [(rows, width, jnp.float32)]

    def price(hook, kinds=(), dtypes=()):
        plan = attention_mosaic_program.forward_block_plan((rows, width), None, jnp.bfloat16,
                                                            (hook, kinds, dtypes))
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

    assert price(first_branch, (template.Kind.HEAD,), ("float32",))[0] == serial

    def prologue(q, positions):
        return siblings(q.astype(jnp.bfloat16)) + positions.astype(jnp.float32)

    expected = resources.live_registers(family, [], [(rows, width, jnp.bfloat16)] * 5
                                        + [(rows, 1, jnp.float32)])
    for hook in (prologue, jax.jit(prologue)):
        assert registers.prologue_registers(family, rows, width, jnp.float32, hook, (), (), ()) == expected

    traces = []

    class Counted(template.Capped):
        def __call__(self, *args):
            traces.append(args[0].shape)
            return super().__call__(*args)

    for _ in range(2):
        capped = tuning.prepared_as(Counted(4.0))
        attention_mosaic_program.score_places(template.Hooks(score=Hook(capped)))
    assert len(traces) == 1

    @tuning.one_call
    def captured():
        bias = jnp.asarray(0.125, jnp.float32)
        def score(s, q, k):
            traces.append(s.shape)
            return s + bias

        hooks = template.Hooks(score=Hook(score))
        for probe in (attention_mosaic_program.hook_reduces, attention_mosaic_program.varying_slopes,
                      attention_mosaic_program.transposable, attention_mosaic_program.score_places):
            probe(hooks)
            count = len(traces)
            probe(hooks)
            assert len(traces) == count
        return weakref.ref(bias)

    ref = captured()
    gc.collect()
    assert ref() is None


def test_epilogue_caching_and_sharded_xla_hook(without_deterministic_ops):
    """Numerics-keyed cache, no tracer leaks, single-trace reuse, and collective-free sharded XLA hook."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device, lowered_for
    from sharded import collectives
    from test_attention_mosaic import _sd, gated_step

    from dew.nn.kernels.generation import run_precision
    from dew.nn.kernels.templates import attention_route
    from dew.nn.numerics import ACCURATE

    cfg = UNSPLIT["sm90"]
    tile = (64, 128)
    ones = jnp.ones(tile, jnp.float32)

    def num_scaled(out):
        return out * (2.0 if generation.numerics().forms == "accurate" else 3.0)

    def positioned(s, q, k):
        return s + (q if generation.numerics().forms == "accurate" else k)

    hooks = template.Hooks(score=Hook(positioned))
    default, _ = attention_mosaic_program.output_program(num_scaled, (), (), tile)
    assert attention_mosaic_program.score_places(hooks) == (False, True)
    with run_precision(ACCURATE):
        accurate, _ = attention_mosaic_program.output_program(num_scaled, (), (), tile)
        assert attention_mosaic_program.score_places(hooks) == (True, False)
    assert float(jax.extend.core.jaxpr_as_fun(default)(ones)[0][0, 0]) == 3.0
    assert float(jax.extend.core.jaxpr_as_fun(accurate)(ones)[0][0, 0]) == 2.0

    @jax.jit
    def traced(bias):
        holder = _Box(bias)
        for gate in (lambda out, *, b=bias: out + b, lambda out, *, box=holder: out + box.bias):
            attention_mosaic_program.output_program(gate, (), (), tile)
        return bias

    traced(jnp.float32(1.0))
    for held in attention_mosaic_program._ENTRYWISE.values():
        prog, _ = held[0]
        assert not any(isinstance(c, Tracer) for c in (() if prog is None else prog.consts))

    # One trace shared across pricing and emission; fresh outside a call.
    def centred(out, gate):
        return _gate(out, gate) - jnp.mean(out, axis=-1, keepdims=True)

    spans_64 = template.spans(128, 128, 1, causal=True)
    seen_tiles, queries = [], []

    @jax.jit
    def independent(q, positions):
        return -q, positions + 1

    def query(q, positions):
        queries.append(q.shape)
        return independent(q, positions)[0]

    def counted(out, gate):
        seen_tiles.append(out.shape)
        return centred(out, gate)

    def run_counted(q, k, v, g):
        hooks = template.Hooks(query=Hook(query), output=Hook(counted, (Side(g, template.Kind.OUTPUT),)))
        with generation.assumed("sm90", interpreted=True), _pinned(cfg):
            return attention_mosaic.forward(q, k, v, spans_64, hooks, interpret=True)

    jax.jit(run_counted).trace(*_drawn((1, 128, 2, 1), jnp.bfloat16, 64)(0))
    assert seen_tiles.count((64, 64)) == queries.count((64, 64)) == 1, (seen_tiles, queries)
    _, read = registers.staged_prologue_for(64, 64, jnp.bfloat16, query, (), (), ())
    assert read == (True, False)
    apart = [attention_mosaic_program.output_program(counted, (template.Kind.OUTPUT,), ("bfloat16",),
                                                     (64, 64))[0] for _ in range(2)]
    assert apart[0] is not apart[1]

    # Batch-sharded XLA output hook emits zero collectives.
    def xla_gated(out, gate):
        return template.output_hooked_rows(out, _gate, (Side(gate, template.Kind.OUTPUT),))

    xla_step = jax.grad(lambda out, gate: xla_gated(out, gate).sum(), argnums=(0, 1))
    shape = (2, 64, 4, 32)
    mesh = _device("sm90", (("data", 2),))
    placed = [jax.ShapeDtypeStruct(
        shape, jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("data")))] * 2
    with generation.assumed("sm90"), jax.set_mesh(mesh):
        for fn in (xla_gated, xla_step):
            assert not collectives(jax.jit(fn).lower(*placed).compile())
    out_v, gate_v = (jax.random.normal(jax.random.key(seed), shape) for seed in (0, 1))
    assert (xla_gated(out_v, gate_v) == out_v * jax.nn.sigmoid(gate_v)).all()

    # Two wide Q/K/V trees plus the output and its cotangent. A zero-filled
    # second pullback on the common path exceeds that budget.
    length = 12288
    spans = template.spans(length, length, 1, causal=True, block_groups=jnp.arange(length)[None] // 384)
    q, k = _sd(1, length, 16, 256), _sd(1, length, 4, 256)
    tile = attention_mosaic.BackwardTiles(64, 64, 1, 2, family="mma.sync", fused=True, shared_keys=True)
    with _pinned(backward=tile):
        step = gated_step(attention_route.attend, spans)
        memory = lowered_for(step, (q, k, k, q, q), "sm80").compile().memory_analysis()
    assert memory.temp_size_in_bytes <= 2 * 4 * (q.size + 2 * k.size + q.size)
