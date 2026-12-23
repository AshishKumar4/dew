"""A served weight's layout chosen by what reads it (row 19336). Each product reading a weight at its stored
path asks once whether it lies depth-contiguous (`laid`); a server traces the steps it will run, planning no
kernel, and where each read would route with its weight as a checkpoint stores it and with its depth
contiguous (`[..., width, depth]` in memory) decides which way the weight lies (`readers_layout`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import math
from collections.abc import Callable, Collection, Iterable

import jax
import numpy as np

from dew import _cache

type Path = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Product:
    """A layer's product as its read is routed (`grouped_matmul.read_route`), as data: the shapes of the rows
    and the matrix one device's launch reads, `[rows, depth]` and `[depth, width]` or a bank of them, their
    dtype and the output's, the precision it runs at, whether that launch sees them whole, and what a selector
    reads where the product ran: whether it was a draw's (`_cache.EXPERT_WIRE`) and the kernels named there
    (`generation.chosen`, a step's own blocks' among them)."""

    rows: tuple[int, int]
    matrix: tuple[int, ...]
    dtypes: tuple[np.dtype, np.dtype]
    precision: jax.lax.PrecisionLike
    whole: bool
    drawn: bool
    named: tuple[tuple[str, str], ...]

    def route(self, *, laid: bool) -> str | None:
        """The kernel it routes to with its matrix `laid` depth-contiguous or as stored, None where the kernel
        named there refuses it so."""
        from dew.nn.kernels import generation, grouped_matmul
        from dew.nn.programs import on_each_device

        with (_cache.EXPERT_WIRE(self.drawn), generation.chosen(**dict(self.named)),
              on_each_device() if self.whole else contextlib.nullcontext()):
            if laid and _stored_only():
                return None
            dtype, out_dtype = self.dtypes
            return grouped_matmul.read_route(jax.ShapeDtypeStruct(self.rows, dtype), jax.ShapeDtypeStruct(
                self.matrix, dtype), out_dtype, self.precision, laid=laid, whole=self.whole)


class _Reads:
    """The reads a block's traces collected (`reads`), each the stored paths one product reads for, hashed by
    identity: JAX keys its traces on it (`dew._cache.KERNEL_READS`)."""

    def __init__(self) -> None:
        self.reads: list[tuple[tuple[Path, ...], _Product]] = []


_cache.collecting(_cache.KERNEL_READS, "reads")


def laid(path: tuple | None, rows: jax.Array, matrix: jax.Array | jax.ShapeDtypeStruct, out_dtype, precision,
         *, routed: int | None = None) -> bool:
    """Whether the weight at `path` (`projections.kernel_path`'s, None for a value no parameter holds) lies
    depth-contiguous in the program traced (`projections.depth_contiguous`), its read by a product of `rows`
    (`[..., depth]`) by `matrix` (`[depth, width]`) in its dtype, or of a bank (`[groups, depth, width]`) each
    of `rows` is `routed` to so many groups of, recorded where a trace records reads: as the call one device's
    launch takes, its own rows where every axis of the mesh traced under splits complete rows
    (`projections.mapped_shards`' rule), a bank's shared evenly by the groups the traced layout places there;
    the rows as they are, seen split, where they do not split alone."""
    from dew.nn.kernels import projections
    from dew.nn.sharding import automatic_axes, placed_layout, stored_repeats

    collected = _cache.KERNEL_READS.value
    if path is not None and collected is not None:
        split = None if placed_layout() is None else projections.rows_split(rows)
        count = math.prod(rows.shape[:-1]) if split is None else projections.device_rows(rows, split).shape[0]
        shape = tuple(matrix.shape)
        if routed is not None:
            count, shape = count * routed, (projections.device_groups(path, matrix), *shape[1:])
        named = tuple((str(choice), kernel) for choice, kernel in _cache.KERNEL_CHOICES.value
                      if choice != "layer_scan")  # `readers_layout`'s own.
        collected.reads.append((
            tuple(tuple(entry.key for entry in each) for each in stored_repeats(path)),
            _Product((count, shape[-2]), shape, (np.dtype(matrix.dtype), np.dtype(out_dtype)), precision,
                     split is not None or not automatic_axes(), bool(_cache.EXPERT_WIRE.value), named)))
    return projections.depth_contiguous(path)


def _stored_only() -> bool:
    """Whether a block names a route whose kernels read a served weight only as a checkpoint lays it: a fused
    epilogue or prologue, or a joint product of several projections (a fused MLP, gate and up or attention's
    maps side by side, joined gates), each of which hands a depth-contiguous matrix to its projections apart
    (`joined`'s `laid` need), so a server laying it would not run the route it names."""
    from dew.nn.kernels import generation

    choice = generation.Choice
    joint = (choice.GATED_MLP, choice.GATE_UP, choice.QKV, choice.DELTA_GATES)
    fused = (choice.GEMM_EPILOGUE, choice.GEMM_PROLOGUE)
    return (any(generation.kernel_named(each) == "fused" for each in fused)
            or any(generation.kernel_named(each) not in (None, "apart") for each in joint))


def readers_layout(steps: Iterable[Callable[[], None]], candidates: Collection[frozenset[Path]], *,
                   alone: bool = False) -> frozenset[Path]:
    """The stored paths a server lays depth-contiguous: of `candidates` (groups of paths laid together: a
    matrix, or an expert layer's banks), each group some read of the steps (each a call tracing one
    abstractly) takes only so, or on Rime's launch where it lies so (a decode's few rows, its split GEMV), and
    none refuses so. Compiled at 1, 4 and 16 rows for a B300, at 4 for a B200 and at 1 and 4 for an H100, a
    two-layer decoder's step so laid made no more launches and held no more temporaries, on the H100 61
    launches against 83; no GPU has timed it. With `alone`, a server's of one row a device, each group read so
    at all, as XLA reduces a lone row where no Rime launch takes it. A read refused both ways (rows a mesh
    splits, for a kernel a block names) decides nothing, its call refusing by name as it traces.

    The trace is one no program emits, so every selector takes its generic program and plans, certifies and
    compiles no launch (`generation.drawing`), and a decoder runs its like layers under one scanned body,
    whose reads name every one of them (`sharding.stored_repeats`); each distinct product is routed once the
    traces are done, in the context around the call (a server's mesh, roles and numerics,
    `Programs.context`): a decoder's steps certified their attention's launches at each step's shapes, a layer
    at a time, which took several times its server's first compile."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.grouped_matmul import RIME

    collected = _Reads()
    with _cache.KERNEL_READS(collected), generation.drawing(), generation.chosen(layer_scan="scanned"):
        for step in steps:
            step()
    routes = {product: (product.route(laid=False), product.route(laid=True)) for product in dict.fromkeys(
        product for _, product in collected.reads)}
    reads: dict[Path, set[tuple[str | None, str | None]]] = collections.defaultdict(set)
    for paths, product in collected.reads:
        for path in paths:
            reads[path].add(routes[product])

    def lies(group: frozenset[Path]) -> bool:
        ways = {way for path in group for way in reads[path]} - {(None, None)}
        return (bool(ways) and all(laid is not None for _, laid in ways)
                and (alone or any(stored is None or laid == RIME.name for stored, laid in ways)))

    return frozenset(path for group in candidates if lies(group) for path in group)
