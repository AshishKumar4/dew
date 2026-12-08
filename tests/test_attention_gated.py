"""An output hook fused into the Mosaic forward's epilogue (row 1956, M-NA-47): a pointwise gate over a
forward 256 wide finishes a chunk of columns at a time in one launch of every value column, the gate read at
its own bytes; a hook laid at the whole width keeps the whole-width finish; each on par with the reference
(check 1)."""


import jax
import jax.extend.core
import jax.numpy as jnp
import pytest
from generation_support import INTERPRETS
from jax.core import Tracer
from reference_error import assert_as_exact

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_mosaic_program
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel

SEEDS = 8


def _gate(out, gate):
    """An output gate, `o * sigmoid(g)` (Qwen3-Next's and Qwen3.5's gated attention)."""
    return out * jax.nn.sigmoid(gate)


def _gated(gate) -> template.Hooks:
    """`_gate` over `gate` `[B, Q, H, Dv]` (`Kind.OUTPUT`)."""
    return template.Hooks(output=Hook(_gate, (Side(gate, template.Kind.OUTPUT),)))


UNSPLIT = {"sm90": attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma")}
"""A launch of every value column (`Tiles.columns` None) on an H100's family, pinned, so the epilogue its
width takes is the one judged whatever tile a derivation would pick (an A100's registers hold no such tile
at width 256, its derivation splitting the columns)."""


def test_epilogue_registers_follow_last_uses_across_a_nested_hook():
    """A serial chain of tile operations has the same peak at two and at twelve operations. A helper
    retaining four BF16 siblings, with the outer FP32 tile still live, needs more space than that chain."""
    from dew.nn.kernels.templates import attention_mosaic_registers as registers, resources

    cfg = UNSPLIT["sm90"]
    with generation.assumed("sm90"):
        family = attention_mosaic_program.bundle_of(cfg, jnp.bfloat16)
    rows, width = cfg.block_q, 256
    carried = [(rows, width, jnp.float32)]

    def price(hook):
        plan = attention_mosaic_program.forward_block_plan(width, None, jnp.bfloat16, has_output_mod=True,
                                                          training=False, output=(hook, (), ()), rows=rows)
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
        outer = jnp.abs(x)
        return outer + siblings(x.astype(jnp.bfloat16))

    serial, plan = price(chain)
    parallel, _ = price(branched)
    chunk = plan.epilogue_chunk(family, width, jnp.bfloat16, rows=rows)
    def required(*dtypes):
        return (resources.live_registers(family, carried, [(rows, chunk, dt) for dt in dtypes])
                + 2 * family.row_registers(rows, jnp.float32))

    assert serial == price(jnp.sin)[0] == required(jnp.float32, jnp.float32)
    assert parallel == required(jnp.float32, *([jnp.bfloat16] * 5)) > serial

    def by_tile(x):
        return jax.lax.cond(x.shape[0] == rows, jnp.sin, branched, x)

    assert price(by_tile)[0] == serial

    def only_first(x, choose):
        return jax.lax.cond(choose > 0, lambda y: (jnp.sin(y), branched(y)),
                            lambda y: (jnp.cos(y), y), x)[0]

    plan = attention_mosaic_program.forward_block_plan(width, None, jnp.bfloat16, has_output_mod=True,
                training=False, output=(only_first, (template.Kind.HEAD,), ("float32",)), rows=rows)
    assert registers._epilogue_registers(family, carried, rows, width, jnp.bfloat16,
                                         residuals=False, plan=plan) == serial

    # The [Q,1] positions survive the helper's peak until the final addition.
    def prologue(q, positions):
        outer = positions.astype(jnp.float32)
        return siblings(q.astype(jnp.bfloat16)) + outer

    actual = registers.prologue_registers(family, rows, width, jnp.float32, prologue, (), (), ())
    expected = resources.live_registers(family, [], [(rows, width, jnp.bfloat16)] * 5
                                                  + [(rows, 1, jnp.float32)])
    assert actual == expected


def _wide(queries: int, width: int):
    """A draw of a causal call's query, key and value `width` wide and a bf16 gate."""
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        shapes = ((1, queries, 2, width), (1, queries, 1, width), (1, queries, 1, width),
                  (1, queries, 2, width))
        return tuple(jax.random.normal(stream, shape, jnp.float32).astype(jnp.bfloat16)
                     for stream, shape in zip(streams, shapes, strict=True))

    return draw


@INTERPRETS
@pytest.mark.parametrize("device", ["sm90", "sm80"])
def test_a_wide_gated_launch_is_on_par_with_its_16_bit_gate_interpreted(device):
    """A bf16 gate over a forward 256 wide under the interpreter: a pointwise gate in one launch of every
    value column (pinned on an H100, `UNSPLIT`), finished a chunk of columns at a time with the gate's own
    columns (`attention_mosaic_program.forward_block_plan`); a gate its hook lays at the whole width (a
    reshape to `[-1, 256]`, no chunk's) at the tiles its call derives, the whole width's; one reading its
    width (`out.shape[-1]`), shape-preserving, in the pinned launch finished whole; the gate read at its own
    bytes and widened as the hook takes it; all five hooks on par with the shared reference (check 1)."""
    queries, width = 128, 256
    spans = template.spans(queries, queries, 1, causal=True)
    hooks = ("pointwise", "whole-width", "width-reading", "rows-reading", "entrywise-at-its-tile-alone")

    def hooked(hook: str, gate):
        if hook == "pointwise":
            return _gated(gate)
        if hook == "width-reading":
            # Shape-preserving at every width, its constant its width's: a chunk's would scale it wrong.
            def scaled(out, g):
                return out * jax.nn.sigmoid(g) * (out.shape[-1] / width)

            return template.Hooks(output=Hook(scaled, (Side(gate, template.Kind.OUTPUT),)))
        if hook == "rows-reading":
            # Its constant its tile's rows' and width's: 1 at the launch's 64 x 256 tile, another elsewhere.
            def tiled(out, g):
                return out * jax.nn.sigmoid(g) * (out.shape[-1] / width if out.shape[0] >= 64 else 1.0)

            return template.Hooks(output=Hook(tiled, (Side(gate, template.Kind.OUTPUT),)))
        if hook == "entrywise-at-its-tile-alone":
            # Entrywise at a launch's own tile, a transpose at another's rows (8, a tile the epilogue's
            # pricing read alone): priced and walked at the one tile, its config's (train 1362's F6).
            def tiled(out, g):
                gated = out * jax.nn.sigmoid(g)
                return gated.T.reshape(gated.shape) if out.shape[0] == 8 else gated

            return template.Hooks(output=Hook(tiled, (Side(gate, template.Kind.OUTPUT),)))
        return template.Hooks(output=Hook(lambda out, g: out * jax.nn.sigmoid(g.reshape((-1, width))),
                                          (Side(gate, template.Kind.OUTPUT),)))

    def ours(query, key, value, gate):
        results = {}
        for hook in hooks:
            pins = ({attention_mosaic.MosaicForward: UNSPLIT[device]}
                    if hook != "whole-width" and device in UNSPLIT else {})
            with generation.assumed(device, interpreted=True), tuning.pinned(pins):
                results[hook] = attention_mosaic.forward(query, key, value, spans, hooked(hook, gate),
                                                         interpret=True)
        return results

    def reference(query, key, value, gate):
        # On the `[128, 256]` output tile handed to `output_hooked`, every hook evaluates `out * sigmoid(g)`.
        return dict.fromkeys(hooks, template.reference(query, key, value, spans, _gated(gate)))

    assert_as_exact(jax.jit(ours), jax.jit(reference), _wide(queries, width),
                    f"mosaic forward, five bf16 gates 256 wide on {device}", seeds=SEEDS)


SPLIT = {"sm90": attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma", columns=128)}
"""Launches of 128 of the value columns each on an H100's family, pinned: a hook of the whole output runs
past their joined columns in XLA (`attention_mosaic_program.forward_block_plan`'s split)."""


def _pinned(hook, tiles, spans):
    """A Mosaic forward of `(query, key, value, gate)` under the output hook `hook(out, gate)` on an H100's
    family under the interpreter, pinned to `tiles`."""
    def ours(query, key, value, gate):
        hooks = template.Hooks(output=Hook(hook, (Side(gate, template.Kind.OUTPUT),)))
        with generation.assumed("sm90", interpreted=True), tuning.pinned({attention_mosaic.MosaicForward:
                                                                            tiles}):
            return attention_mosaic.forward(query, key, value, spans, hooks, interpret=True)

    return ours


def test_an_output_hooks_epilogue_program_is_the_one_its_runs_numerics_trace():
    """An output hook whose program reads the run's numerics (`generation.numerics`), traced for a launch's
    epilogue (`attention_mosaic_program.entrywise_hook`) under the default numerics and then under accurate
    ones: each run's program its own, held by the context it was traced in, where a cache keyed by the hook
    and tile alone replayed the first under the second (train 1375's F4)."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import ACCURATE

    def hook(out):
        return out * (2.0 if generation.numerics().forms == "accurate" else 3.0)

    tile = (64, 128)
    ones = jnp.ones(tile, jnp.float32)
    default = attention_mosaic_program.entrywise_hook(hook, (), (), tile)
    with run_precision(ACCURATE):
        accurate = attention_mosaic_program.entrywise_hook(hook, (), (), tile)
    (default_out,) = jax.extend.core.jaxpr_as_fun(default)(ones)
    (accurate_out,) = jax.extend.core.jaxpr_as_fun(accurate)(ones)
    assert float(default_out[0, 0]) == 3.0 and float(accurate_out[0, 0]) == 2.0


class _Box:
    """An ordinary object holding a value, neither callable nor a dataclass (`tuning.holdable` holds it)."""

    def __init__(self, bias):
        self.bias = bias


@pytest.mark.parametrize("held", ["keyword default", "an object's attribute"])
def test_an_epilogue_program_holds_no_tracer_of_its_callers_trace(held):
    """An output hook of a keyword default traced in its caller (`def gate(o, *, bias=bias)`, `bias` a value
    of an enclosing jit), or of an ordinary object holding it (`box=_Box(bias)`, which `tuning.holdable`
    holds), its epilogue program traced inside that jit (`entrywise_hook`): no program the epilogue cache
    holds (`_ENTRYWISE`) closes over a tracer once the trace ends, a hook so captured never held
    (`tuning.holdable` reads keyword defaults, train 1389's P1; a program capturing a tracer is never held,
    `attention_mosaic_program.output_program`, train 1427's)."""
    tile = (64, 128)

    @jax.jit
    def traced(bias):
        if held == "keyword default":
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
        program = held[0]
        constants = () if program is None else program.consts
        assert not any(isinstance(constant, Tracer) for constant in constants)


def _centred(axis: int = -1):
    """A gate less its row's mean along `axis` (`out - mean(out)`, no entrywise program), a closure over it:
    a hook no cache holds past a call (`tuning.holdable`), where one closing over nothing is held whole."""
    def centred(out, gate):
        return _gate(out, gate) - jnp.mean(out, axis=axis, keepdims=True)

    return centred


def test_a_calls_pricing_and_emission_read_one_program_of_its_hook():
    """A closure hook (none held past its call) in a pinned H100 forward 64 wide at its 64 x 64 tile, traced
    as the forward lowers: its program, which the launch's plan (`forward_block_plan`) and its epilogue
    (`output_program`) both read, traced once, a tile's call of the hook the program's one trace, where
    each reading traced its own (train 1461's review; row 14280: the forward's own making, `tuning.one_call`
    in `attention_mosaic.forward`, not one assembled beside it); outside a call each reading of the program
    traces its own, holding none of the call's."""
    queries, width = 128, 64
    spans = template.spans(queries, queries, 1, causal=True)
    tiles = []

    def counted(out, gate):
        tiles.append(out.shape)
        return _centred()(out, gate)

    query, key, value, gate = _wide(queries, width)(0)
    jax.jit(_pinned(counted, UNSPLIT["sm90"], spans)).trace(query, key, value, gate)
    assert tiles.count((64, width)) == 1, tiles
    kinds, dtypes, tile = (template.Kind.OUTPUT,), ("bfloat16",), (64, 64)
    hook = _centred()
    apart = [attention_mosaic_program.output_program(hook, kinds, dtypes, tile) for _ in range(2)]
    assert apart[0] is not apart[1]




def test_an_output_hook_in_xla_keeps_a_batch_sharded_output_and_its_gate_on_their_devices():
    """A gate applied in XLA (`template.output_hooked_rows`, the route's where its launch leaves the output
    hook, a split forward's) over a batch two compile-only H100s split, its output and its gate `[B, Q, H,
    Dv]` each a row a device: lowered with its step, neither moves anything between the devices (each row's
    gate read where it lies), and its value is each row's and head's own gate's, where a gate read at traced
    row and head indices was gathered whole onto every device and its gradient reduce-scattered back."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device
    from sharded import collectives

    def gated(out, gate):
        return template.output_hooked_rows(out, lambda tile, g: tile * jax.nn.sigmoid(g),
                                           (Side(gate, template.Kind.OUTPUT),))

    def step(out, gate):
        return jax.grad(lambda out, gate: gated(out, gate).sum(), argnums=(0, 1))(out, gate)

    shape = (2, 64, 4, 32)
    mesh = _device("sm90", (("data", 2),))
    rows = NamedSharding(mesh, PartitionSpec("data"))
    placed = [jax.ShapeDtypeStruct(shape, jnp.float32, sharding=rows)] * 2
    with generation.assumed("sm90"), jax.set_mesh(mesh):
        for fn in (gated, step):
            assert not collectives(jax.jit(fn).lower(*placed).compile())
    out, gate = (jax.random.normal(jax.random.key(seed), shape) for seed in (0, 1))
    assert (gated(out, gate) == out * jax.nn.sigmoid(gate)).all()
