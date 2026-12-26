"""Project a tuned Triton launch's actual Pallas grid and arithmetic onto Rime's hardware model."""

import math
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import rime
from jax._src import core
from jax._src.pallas import primitives as pallas
from jax._src.state import primitives as state
from jax.experimental.pallas import triton
from jax.extend import core as jcore

from dew._rime import facts, op_work
from dew.nn import programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import targets
from dew.nn.kernels.templates import kernel_names

_FORMS = {**dict.fromkeys(op_work.APPROXIMATED, facts.Work(exponentials=1)),
          correctly_rounded_divide_p: facts.IEEE_DIVISION}


def _words(var, threads: int) -> int:
    """A tile's register words per thread. Refs, tokens and literals need no register tile."""
    aval = var.aval
    if not isinstance(aval, core.ShapedArray) or jnp.issubdtype(aval.dtype, jax.dtypes.extended):
        return 0
    bits = 1 if aval.dtype == jnp.bool_ else facts.itemsize_bits(aval.dtype)
    return math.ceil(math.prod(aval.shape) * bits / (32 * threads))


def _tile(body: jcore.Jaxpr, target: targets.GpuTarget, threads: int,
          refs: Mapping[core.Atom, int]) -> tuple[facts.Work, int] | None:
    """One program's arithmetic and peak live words. Static scans issue their body once per
    iteration. A data-dependent trip count or branch gives the sweep no analytical rank."""
    flat, _, _ = programs.flattened(body)
    live = {var for var in flat.outvars if programs.computed(var)}
    words = peak = sum(_words(var, threads) for var in live)
    work = facts.Work()
    for eqn in reversed(flat.eqns):
        used = any(var in live for var in eqn.outvars)
        for var in eqn.outvars:
            if var in live:
                live.remove(var)
                words -= _words(var, threads)
        if eqn.primitive in (state.get_p, pallas.load_p, state.swap_p, pallas.swap_p):
            # A BlockSpec can expose the entire sequence. Only the slice returned by a
            # load crosses the memory interface. A store with no used old value reads nothing.
            if used and (at := refs.get(eqn.invars[0])) is not None:
                read = facts.stored(eqn.outvars[0].aval)
                work += facts.Work(device_reads=(0,) * at + (read,))
        elif eqn.primitive is jax.lax.scan_p:
            nested = programs.scan_body(eqn)
            bindings: dict[core.Atom, int] = {
                inner: refs[outer] for inner, outer in zip(nested.invars, eqn.invars, strict=True)
                if programs.computed(outer) and outer in refs
            }
            child = _tile(nested, target, threads, bindings)
            if child is None:
                return None
            step, held = child
            work += facts.repeated(step, eqn.params["length"])
            peak = max(peak, words + held)
        elif eqn.primitive in (jax.lax.while_p, jax.lax.cond_p):
            return None
        elif not op_work.is_free_primitive(eqn.primitive):
            work += op_work.operation_work(eqn.primitive, [v.aval for v in eqn.invars],
                                           [v.aval for v in eqn.outvars], eqn.params, target, forms=_FORMS)
        for var in eqn.invars:
            if programs.computed(var) and var not in live:
                live.add(var)
                words += _words(var, threads)
        peak = max(peak, words)
    return None if work.unpriced_operations else (work, peak)


def launch(kernel: jcore.JaxprEqn, target: targets.GpuTarget) -> facts.EmittedLaunch | None:
    """One native Pallas Triton launch, including the whole buffers behind its tiles.
    Compiler-managed shared memory is unknown until compilation. An aliased output shares
    its input's allocation. Extra reads of a broadcast operand are served by L2."""
    params = kernel.params
    compiler = params.get("compiler_params")
    held = compiler.get("triton") if isinstance(compiler, Mapping) else compiler
    if not isinstance(held, triton.CompilerParams):
        return None
    grid = params["grid_mapping"]
    if grid.num_dynamic_grid_bounds:
        return None
    count = math.prod(grid.grid)
    warps = 4 if held.num_warps is None else held.num_warps  # pallas_call_registration
    threads = warps * target.multiprocessor.warp_threads
    body = params["jaxpr"]
    refs: dict[core.Atom, int] = {var: i for i, var in enumerate(body.invars[:len(kernel.invars)])}
    tile = _tile(body, target, threads, refs)
    if tile is None:
        return None
    work, live = tile
    aliases = {out for _, out in params["input_output_aliases"]}
    inputs = [v.aval for v in kernel.invars]
    outputs = [v.aval for i, v in enumerate(kernel.outvars) if i not in aliases]
    issued = facts.repeated(work, count)
    reads = sum(max(0, size - facts.stored(inputs[at])) for at, size in enumerate(issued.device_reads))
    total = issued.replace(device_bytes=facts.stored(*inputs, *outputs), device_reads=(),
                           l2_bytes=reads, kernels=1)
    resident = rime.schedule_thread_programs(target, threads, live)
    name = kernel_names.kernel_of(params.get("name") or "")[0]
    return facts.EmittedLaunch(name, total, count, max(1, resident), warps, (live,))
