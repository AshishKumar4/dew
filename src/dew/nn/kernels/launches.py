"""Dew's per-shard launch point for Pallas Triton and TPU kernels."""

import contextlib
import contextvars
import dataclasses
import functools
import threading
from collections.abc import Callable
from typing import NamedTuple

import jax
from jax._src import config as jax_config, core as jax_core
from jax.experimental import pallas as pl
from jax.experimental.xla_metadata import set_xla_metadata

from dew import _cache, _records
from dew._records import scoped
from dew.nn import programs
from dew.nn.kernels import generation, kernel_names, outputs
from dew.nn.sharding import checked, computed_from, per_shard

_REGISTERING = threading.Lock()


@functools.cache
def _register_triton() -> None:
    """Register the primitive bodies once at the first launch, preserving JAX's own lowerings."""
    from jax._src.pallas.triton import lowering
    from jax.extend.pallas import register_lowering_rule

    from dew._rime.op_work import reduced_precision
    from dew.nn.derivative_kinds import marked_call_p
    from dew.nn.division import triton_divide
    from dew.nn.division_primitive import correctly_rounded_divide_p

    def marked(*args, call_jaxpr, **_):
        return jax_core.eval_jaxpr(call_jaxpr, (), *args)

    with _REGISTERING:
        register_lowering_rule(_LocalTriton, _lower_local, "gpu")
        for primitive, body in ((marked_call_p, marked), (correctly_rounded_divide_p, triton_divide),
                                (jax.lax.reduce_precision_p, reduced_precision)):
            if primitive not in lowering.triton_lowering_rules:
                lowering.register_lowering(primitive)(
                    lowering.lower_fun(body, multiple_results=primitive.multiple_results))


@dataclasses.dataclass(frozen=True)
class _LocalTriton:
    params: object
    symbol: str


def _lower_local(ctx, *operands, compiler_params: _LocalTriton, jaxpr, name, **params):
    """Give JAX the common symbol for both the custom call and the embedded Triton function."""
    from jax._src.pallas import pallas_call as pallas

    from dew.nn.kernels import kept_lowerings

    symbol = compiler_params.symbol
    _, digest, _ = kernel_names.kernel_of(name)
    body = jaxpr.replace(debug_info=jaxpr.debug_info.replace_func_name(symbol))
    with _records.scoped(kept_lowerings.CALLER, name):
        # The original compiler parameters route through Pallas's platform dispatcher.
        outputs = pallas._pallas_call_lowering(ctx, *operands, compiler_params=compiler_params.params,
                                                jaxpr=body, name=symbol, **params)
    if digest is not None:
        kernel_names.bind_caller(ctx.module_context.module, outputs[0], digest)
    return outputs


def pallas_call(kernel: Callable, *, name: str, **params) -> Callable:
    """`jax.experimental.pallas.pallas_call(kernel, name=name, **params)` held per shard (`_held`), named by
    its `name` and the launch tracing it (`launch_names.named`), with its digest beside: the name its profile
    carries and `tuning._reached` reads its launch back by; its body traced as a launch's (`_traced`), its
    outputs typed as its operands make them (`_typed`); an `out_shape` gives its shapes as its operands'
    axes (`outputs.Output`), its call declaring their dimensions (`outputs.declared`)."""
    from dew.nn.kernels import launch_names

    name = launch_names.named(name)
    _register_triton()
    if (symbol := launch_names.emitted_name(name)) != name:
        from jax.experimental.pallas import triton

        if isinstance(params.get("compiler_params"), triton.CompilerParams):
            params["compiler_params"] = _LocalTriton(params["compiler_params"], symbol)
    out_shape = params.get("out_shape")
    traced = _traced(kernel, params.get("interpret"))
    held = _typed(lambda typed: pl.pallas_call(traced, name=name, **{**params, "out_shape": typed}),
                  outputs.structs(out_shape), name)

    def declaring(*operands):
        stated = outputs.declared(out_shape, operands)
        with set_xla_metadata(**stated) if stated else contextlib.nullcontext():
            return held(*operands)

    return declaring


def _typed(made: Callable, out, name: str) -> Callable:
    """Launch per shard, typing outputs with the manual axes their operands vary over.
    Outside a checked shard map, use their declared types directly."""
    launches = {}

    def launched(*operands):
        typed = jax.tree.map(lambda leaf: _aval(computed_from(leaf, *operands))
                             if checked() and isinstance(leaf, jax.ShapeDtypeStruct) else leaf, out)
        leaves, structure = jax.tree.flatten(typed)
        key = structure, tuple(leaves)
        if key not in launches:
            launches[key] = _held(made(typed), name)
        return launches[key](*operands)

    return launched


def _aval(struct: jax.ShapeDtypeStruct) -> jax_core.ShapedArray:
    """`struct` as the aval Pallas makes of it where it checks the manual axes values vary over
    (`pallas.core`'s conversion of an output's shape): placed on the context's mesh, varying as it states."""
    return jax_core.ShapedArray(struct.shape, struct.dtype, sharding=jax_core.get_cur_mesh_sharding(),
                                manual_axis_type=struct.manual_axis_type)


_INTERPRETING: contextvars.ContextVar[bool | None] = _cache.outside_pricing(
    contextvars.ContextVar("interpreting", default=None))
"""Whether the launch whose body is tracing runs in Pallas's interpreter (`_traced`, every launch's body);
None outside any launch's body."""


def interpreting() -> bool | None:
    """Whether Pallas interprets the current kernel body, or None outside a launch."""
    return _INTERPRETING.get()


@contextlib.contextmanager
def tracing_body(interpret):
    """Within the block, a launch's body traces (`interpreting`), run in Pallas's interpreter where
    `interpret` is given: a launch's own (`_traced`), or a probe of what one traces on its tiles (a hook's
    primitives, `templates.gemm.hooks`). A body a GPU or TPU kernel lowers from traces its integers in 32
    bits whatever `jax_enable_x64` holds, as Mosaic's lowering reads them; the interpreter runs either.
    A body is staged whatever compile-time evaluation encloses its launch (`jax.ensure_compile_time_eval`,
    `programs.on_host`): its primitives of no inputs (a grid's `program_id`) have no eager rule."""
    with (scoped(_INTERPRETING, bool(interpret)),
          contextlib.nullcontext() if interpret else jax.enable_x64(new_val=False),
          jax_config.eager_constant_folding(new_val=False)):
        yield


def _traced(body: Callable, interpret) -> Callable:
    """`body`, tracing within its launch, run in Pallas's interpreter where `interpret` is given
    (`tracing_body`)."""

    @functools.wraps(body)
    def traced(*refs, **options):
        with tracing_body(interpret):
            return body(*refs, **options)

    return traced


def priced_trace(function: Callable, *operands, **keywords) -> jax_core.Jaxpr:
    """`function` traced at `operands`, one device's own, to price the launches it takes (a derivation's
    candidates, `tuning_run._priced`), with no mesh in context (`programs.meshless`): each launch
    traces as inside the `manual_map` that runs it, never at the caller's mesh, whose automatic axes it
    refuses (`per_shard`: a derivation pricing a gated delta net's chunks under an eight-device FSDP mesh
    raised there). It is priced for the caller's GPU, which only that mesh may name (a compile-only GPU's, on
    a host of none), not for this process's default device. Its kernels' names state their identities as a
    pricing trace's (`kernel_names.pricing`), which a run's naming them on its own mesh replaces: set and put
    back with the meshes and the target (`unplaced`'s `within`)."""
    return generation.unplaced(lambda: jax.make_jaxpr(function)(*operands, **keywords),
                               within=(kernel_names.pricing,))


class Mixed(NamedTuple):
    """A computation's price on the GPU a call is chosen for (`mixed_seconds`): its `seconds`, None where it
    has none; and, where Rime's planner declined its launches, why (`declined`), which the same computation
    at other shapes may not meet, where an unpriced one's kinds of launch and work go unpriced at every
    shape."""

    seconds: float | None
    declined: str | None = None


def mixed_seconds(asked, function: Callable, *operands) -> Mixed:
    """`function`'s seconds at `operands` on the GPU a call is chosen for, as its routes trace it, from one
    typed trace (`_mixed`): each Rime launch its program keeps live as Rime's planner quotes it, the XLA work
    around them as Rime prices XLA's fused schedule (`dew._rime.pricing.segments_priced`); none where no GPU
    is targeted, Rime's planner states no price for a launch (it prices its GEMMs' alone) or declines one, or
    XLA's work is unpriced. Held for every call alike, `asked` its key, beside the facts it read
    (`rime_common.held_verdict`). What a caller weighing ways to run one computation (a ranking's pass widths,
    `dew.nn.qsa`) reads of each."""
    from dew._rime import rows_dispatch
    from dew._rime.composites import common as rime_common

    sm = rows_dispatch.target_sm()
    if sm is None:
        return Mixed(None)
    return rime_common.held_verdict(sm, ("mixed", asked), operands,
                                    lambda unplaced: _mixed(sm, function, unplaced))


def _mixed(sm: str, function: Callable, operands: tuple) -> Mixed:
    """`mixed_seconds`' price of `function` at `operands` for target `sm` from its one trace, its Rime
    launches traced as themselves (`rime_common.launch_prices`): the verdicts the launches its program keeps
    live state (`_live_launches`, `rime_common.quoted`) beside the XLA work around them in the same
    program."""
    from dew._rime import pricing
    from dew._rime.composites import common as rime_common

    with rime_common.launch_prices(sm):
        traced = priced_trace(function, *operands)
    flat = pricing.flattened_live(traced.jaxpr, _opened_for_pricing)
    if flat is None:
        return Mixed(None)
    live = _live_launches(flat)
    quoted = rime_common.quoted(live) if live else rime_common.Quote(None, 0.0)
    if quoted.reason is not None or quoted.seconds is None:
        return Mixed(None, quoted.reason)
    around = pricing.segments_priced(flat, generation.gpu_target(), _opened_for_pricing,
                                     programs.is_rime_composite)
    return Mixed(None if around is None else quoted.seconds + around[0])


def _live_launches(flat: jax_core.Jaxpr) -> list:
    """Each Rime launch live in `flat` (a price's trace, `rime_common.launch_prices`) and the planner's
    verdict its results state (`rime_common.stated_quote`), once a launch however many of its results state
    it: a launch the program drops quoted nowhere, and one whose results state none (traced apart from the
    price) priced by none."""
    from dew._rime.composites import common as rime_common

    tagged = {equation.invars[0]: tag for equation in flat.eqns
              if (tag := programs.metadata_tag(equation)) is not None and isinstance(equation.invars[0],
                                                                                     jax_core.Var)}
    launched = []
    for equation in flat.eqns:
        if programs.is_rime_composite(equation):
            stated = [found for var in equation.outvars
                      if var in tagged and (found := rime_common.stated_quote(tagged[var])) is not None]
            name = str(equation.params["name"])
            launched.append(stated[0] if stated else (name, rime_common.Quote(None, None)))
    return launched


def _opened_for_pricing(equation: jax_core.JaxprEqn):
    """A traced call opened for pricing (`programs.flattened`): a Rime launch kept opaque, a high-level op
    expanded, any other call opened (`programs._called_opening`)."""
    if programs.is_rime_composite(equation):
        return None
    if (expanded := programs.high_expansion(equation)) is not None:
        return expanded, expanded.consts, [v for v in equation.invars if programs.computed(v)], None
    return programs._called_opening(equation)


def _held(launch: Callable, name: str) -> Callable:
    """`launch`, each call raising unless run per shard (`per_shard`), the refusal naming it `name`, and
    staged under any enclosing compile-time evaluation, as its body is (`tracing_body`): run eagerly there,
    its lowering re-traces the body (Pallas's interpreter does), which eager folding binds as `tracing_body`
    would not (row 15220)."""

    @functools.wraps(launch)
    def launched(*operands, **options):
        per_shard(name)
        with jax_config.eager_constant_folding(new_val=False):
            return launch(*operands, **options)

    return launched


def tied[Tree](tree: Tree, anchor: jax.Array, *anchors: jax.Array) -> Tree:
    """`tree`'s arrays as the one call of `anchor` and `anchors`, its own operands, reads them: passed through
    an optimization barrier with those, so what the call makes of them is made once they are, and XLA's
    common-subexpression elimination cannot merge it with another call's. HloCSE merges every equal
    instruction of equal operands, and the one value it leaves lives from the first of those calls to the
    last. A barrier after what the call makes forwards its buffer, so the call makes it of these."""
    held, _ = jax.lax.optimization_barrier((tree, (anchor, *anchors)))
    return held
