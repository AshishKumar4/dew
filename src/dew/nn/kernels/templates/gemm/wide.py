"""Dew: a gated MLP's gate and up projections as one product over one wide matrix
(docs/design/kernel-templates.md, Appendix C row 18's formulation (C)): the two matrices' columns
interleaved a `GROUP` at a time (`interleaved`), so each output tile's accumulator holds its gate and up
columns in the same threads' registers, and the epilogue writes only their gated product (`gated`), half
the tile's width: one accumulator where the paired product holds two, and the hidden activation the one
output a forward writes.

`GROUP` is the least run whose gate and up halves every GPU family's accumulator holds in one thread, in whole
tiles of its layout's outermost column tile (WGMMA's and TCGEN05's 8; mma.sync's 8, 16 or 32 as its warps
split a share's columns, `mosaic_sm80.MmaIssuer.specialized`), and the most a tcgen05 epilogue's 64-column
read-out holds a pair of: the epilogue splits its accumulator by selecting registers
(`inline_forms.split_groups`), no instruction, and stores the narrowed output as computed
(`quantized.Form.narrowed`, `stores.Output.narrowed`).
"""

import dataclasses
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp

from dew.nn.kernels import launches
from dew.nn.kernels.templates.gemm import quantized
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook

GROUP = 32
"""The columns of each run of gate or up columns in a wide matrix (the module's docstring)."""

UNIT = 2 * GROUP
"""The columns a tile, or a tcgen05 epilogue's read-out, holds whole pairs of runs in."""


def run_columns(ways: int) -> int:
    """The columns of each run of a wide matrix of `ways` matrices (`interleaved`): `UNIT` over `ways`, so
    every `UNIT` columns of a tile, and of a tcgen05 epilogue's 64-column read-out, hold each matrix's same
    run; a gated MLP's two `GROUP`, a hyper-connection read's four streams 16. A run is whole 8-column tiles
    of an accumulator's layout (`inline_forms.split_groups`)."""
    if ways < 2 or UNIT % ways or (UNIT // ways) % 8:
        raise ValueError(f"a wide matrix interleaves 2, 4 or 8 matrices, whole 8-column runs of {UNIT}, "
                         f"not {ways}")
    return UNIT // ways


def interleaved(*matrices: jax.Array) -> jax.Array:
    """`matrices` (two or more `[..., in, hidden]`, `hidden` whole runs of `run_columns`: a gated MLP's gate
    and up, a hyper-connection's streams' gates) as one wide matrix `[..., in, ways * hidden]`, their columns
    taking turns a run at a time in their order, so a tile's every `UNIT` columns hold each one's same run."""
    shape, run = matrices[0].shape, run_columns(len(matrices))
    if any(matrix.shape != shape for matrix in matrices) or shape[-1] % run:
        raise ValueError(f"a wide matrix interleaves matrices of one shape whose columns are whole "
                         f"{run}-column runs, not {[matrix.shape for matrix in matrices]}")
    *lead, depth, hidden = shape
    runs = (*lead, depth, hidden // run, 1, run)
    return jnp.concatenate([matrix.reshape(runs) for matrix in matrices], axis=-2).reshape(
        *lead, depth, len(matrices) * hidden)


def deinterleaved(wide: jax.Array, ways: int = 2) -> tuple[jax.Array, ...]:
    """A wide matrix's `ways` matrices (`interleaved`'s inverse), its columns' runs apart."""
    *lead, depth, width = wide.shape
    run = run_columns(ways)
    if width % UNIT:
        raise ValueError(f"a wide matrix's {width} columns are no whole {ways}-way runs of {run} columns")
    runs = wide.reshape(*lead, depth, width // UNIT, ways, run)
    apart = (*lead, depth, width // ways)
    return tuple(runs[..., way, :].reshape(apart) for way in range(ways))


def split(acc: jax.Array, ways: int = 2) -> tuple[jax.Array, ...]:
    """An accumulator tile of a wide product of `ways` matrices (`[rows, columns]`, whole `UNIT`s) as each
    one's columns (`[rows, columns / ways]` each; a gated MLP's gate and up): in a compiled GPU epilogue the
    registers holding each run selected where they lie (`inline_forms.split_groups`), elsewhere
    (interpreted, XLA's form of the product) its runs' view."""
    from dew.nn.kernels.templates import inline_forms

    layout = quantized.epilogue_register_layout() if launches.interpreting() is False else None
    if layout is not None:
        return inline_forms.split_groups(acc, run_columns(ways), layout, ways)
    return deinterleaved(acc, ways)


@dataclasses.dataclass(frozen=True)
class Gated:
    """The epilogue of a wide product (`gated_product`): its accumulator rounded to `dtype`, as the paired
    form rounds the gate's and up's products (`gated_mlp.fused_products`), and their gated product
    `hook(gate, up)` (`activations.gated_hook`) its one output, half its tile's width; `saved`, the rounded
    product first, whole, a reverse pass's residual alone (`hooks.Residualized`: written where a derivative
    is taken, `unsaved` elsewhere) unless `returned`, which exposes the rounded product as an ordinary
    output so an outer remat boundary can save it and reconstruct the gated product without re-running the
    wide GEMM. It states its outputs' forms (`out_forms`), which a launch stores them in. `added`, where
    given, adds the projections' biases to the accumulator before its rounding, as each projection's own
    call adds its bias (`projections.bias_epilogue`'s function, a module's own: `gated_product`'s `bias`),
    reading one side, the gate's and up's biases interleaved as their columns are."""

    hook: Callable
    dtype: jnp.dtype
    saved: bool = False
    returned: bool = False
    added: Callable | None = None
    rows_local: ClassVar[bool] = True
    """Each row and `GROUP` of columns of its outputs its own (`locality.bound` binds it as it is): a bias
    side is one value a column, a vector over them (`('columns',)`), every row's alike."""

    def __post_init__(self):
        if self.returned and not self.saved:
            raise ValueError("wide.Gated(returned=True) requires saved=True")

    def __call__(self, acc: jax.Array, *sides: jax.Array) -> tuple[jax.Array, ...]:
        rounded = (acc if self.added is None else self.added(acc, *sides)).astype(self.dtype)
        hidden = self.hook(*split(rounded)).astype(self.dtype)
        return (rounded, hidden) if self.saved else (hidden,)

    @property
    def residuals(self) -> int:
        """Its outputs a reverse pass alone reads (`hooks.Residualized`): the rounded product, where saved
        as an internal residual (`saved and not returned`)."""
        return int(self.saved and not self.returned)

    def unsaved(self) -> "Gated":
        """The epilogue where no derivative is taken: its gated product alone."""
        return dataclasses.replace(self, saved=False, returned=False)

    @property
    def out_forms(self) -> tuple:
        """Each output's form (`Hooks.out_forms`): the rounded product a tile of its own, the gated product
        narrowed to half its tile (`quantized.Form.narrowed`)."""
        return (*((None,) if self.saved else ()), quantized.Form(2, narrowed=GROUP))


@dataclasses.dataclass(frozen=True)
class Narrowed:
    """The epilogue of a wide product of `ways` matrices (`interleaved`) whose one output is `combine` of
    each matrix's product (`split`'s parts, `[rows, columns / ways]` each, fp32) and the side tiles it reads,
    in `dtype`, a `ways`-th of its tile's width (`quantized.Form.narrowed`): a hyper-connection's read of its
    streams (`combine(*gates, *streams)`: each stream's tile its run of a `runs` side, `axes.RUNS`, the
    streams' own layout read in place), no product of the matrices' stored. `combine` is entrywise over the
    rows and the narrowed columns, which a launch reads out a piece of its tile at a time. `rounded`, where
    given, the accumulator rounded to it before `combine` reads its parts (a projection's product as its own
    call rounds it); `saved`, that rounding first, whole, a reverse pass's residual alone
    (`hooks.Residualized`, as `Gated`'s), which its derivative reads in place of the product formed again in
    fp32: its parts' cotangents in the rounding's dtype, the reverse's products then the 16-bit call's
    (`gemm._rounded_accumulators`, `epilogue_vjp.passes_cotangent`), unless `returned`, which exposes it as
    an ordinary output in the wide matrix's column order (a program's own value the algebra pass writes the
    product of, read past the launch, `fusion._narrowed_call`)."""

    combine: Callable
    ways: int
    dtype: jnp.dtype
    rounded: jnp.dtype | None = None
    saved: bool = False
    returned: bool = False
    rows_local: ClassVar[bool] = True
    """Each row and run of columns of its output its own (`locality.bound` binds it as it is)."""

    def __post_init__(self):
        if self.saved and self.rounded is None:
            raise ValueError("wide.Narrowed(saved=True) saves its rounding: it requires `rounded`")
        if self.returned and not self.saved:
            raise ValueError("wide.Narrowed(returned=True) requires saved=True")

    def __call__(self, acc: jax.Array, *sides: jax.Array) -> jax.Array | tuple[jax.Array, jax.Array]:
        parts = acc if self.rounded is None else acc.astype(self.rounded)
        narrowed = self.combine(*split(parts, self.ways), *sides).astype(self.dtype)
        return (parts, narrowed) if self.saved else narrowed

    @property
    def residuals(self) -> int:
        """Its outputs a reverse pass alone reads (`hooks.Residualized`): the rounded product, where saved
        as an internal residual (`saved and not returned`)."""
        return int(self.saved and not self.returned)

    def unsaved(self) -> "Narrowed":
        """The epilogue where no derivative is taken: its narrowed output alone, the same rounding read."""
        return dataclasses.replace(self, saved=False, returned=False)

    @property
    def out_forms(self) -> tuple:
        """Each output's form (`Hooks.out_forms`): the rounded product, where saved, a tile of its own, the
        output narrowed to a `ways`-th of its tile, each `ways` runs of `run_columns` one stored run."""
        return (*((None,) if self.saved else ()), quantized.Form(self.ways, narrowed=run_columns(self.ways)))


def gated_product(rows: jax.Array, wide: jax.Array, hook: Callable, *, out_dtype, saved: bool = False,
                  name: str | tuple[str, ...] | None = "gate_up", precision=None,
                  interpret_on_cpu: bool = False, bias: Hook = NO_HOOK) -> jax.Array:
    """`rows` (`[tokens, in]`) through a gated MLP's gate and up projections held as one wide matrix (`[in, 2
    * hidden]`, their columns interleaved a `GROUP` at a time, `interleaved`): one product, one accumulator,
    whose epilogue writes their gated product `hook(gate, up)` alone (`[tokens, hidden]` in `out_dtype`, each
    projection rounded to it first, as the paired form rounds them, `gated_mlp.fused_products`;
    `activations.gated_hook`), half its tile's width (`Gated`; formulation (C),
    docs/design/kernel-templates.md §3). `saved`: the rounded wide product (`[tokens, 2 * hidden]`, gate and
    up interleaved) stored too where a derivative is taken, never returned (`Gated.residuals`), the reverse
    pass's residual under `name` (`gemm.gemm`'s `named`, a remat policy's label; None, unlabelled), from which
    it forms the
    gate's and up's cotangents (the hook's VJP) for one input gradient and one kernel gradient of the wide
    matrix; an inference's launch stores the gated product alone. Unsaved, the reverse pass forms the
    product again.
    Its route is the dense product's (`grouped_matmul.GROUPED`): the template's launch where it stores the
    narrowed output (`quantized.forms_refusal`), XLA's otherwise, the same function of the product. `bias`,
    the gate's and up's biases as the epilogue adds them before its rounding (`Gated`'s `added`, its function;
    its side `[2 * hidden]` on `('columns',)`, interleaved as the matrix is), its side's gradient the
    epilogue's (`gemm.gemm`'s); `NO_HOOK`, none."""
    from dew.nn.kernels import gemm

    dtype = jnp.dtype(out_dtype)
    named = (name, None) if saved else ()
    epilogue = Hook(Gated(hook, dtype, saved, added=bias.fn), bias.sides)
    outs = gemm.gemm(rows, wide, None, epilogue=epilogue, out_dtype=dtype,
                     out_dtypes=(dtype,) * (1 + saved), precision=precision,
                     interpret_on_cpu=interpret_on_cpu, named=named)
    return outs[0]
