"""A server's prefill on a mesh of its own (`Server.from_task`'s `prefill_mesh`), as disaggregated serving
splits a pool's devices: the prompts' pieces run there, over a copy of the weights, and the rows they leave
move to the decoding mesh, which a step seats them on.

The decoding mesh holds every row between steps, whole or in its pool's pages, and the prefill mesh none: a
piece that goes on from others, or from a shared prefix's pages, is lent what its row holds
(`dew.inference.serving_kernel.lent_rows`) and hands back its row's state and the pages it wrote, so a row
preempted, withdrawn or read again by reloaded weights leaves nothing behind there. A prompt cut into many
pieces sends its earlier pages over with each."""

from __future__ import annotations

import contextlib
import dataclasses
import functools

import jax
from flax import linen as nn
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, Sharding

from dew import _cache
from dew._coordination import spanned
from dew.batch import Variables
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.distributed.placement import placed_bytes
from dew.distributed.regions import moved
from dew.inference.serving_kernel import (
    Admission,
    Dense,
    Dispatched,
    Piece,
    Placement,
    apart_program,
    narrow_shapes,
)
from dew.inference.serving_moves import on_mesh, row_groups
from dew.inference.serving_rows import PagedRows, Rows
from dew.mesh import batch_axes
from dew.nn.coded_rows import fp8_moved_to, laid_fp8_shares
from dew.nn.kernels.options import shapes_of
from dew.nn.progress import Progress
from dew.nn.sharding import FORWARD, placing, whole
from dew.sampling.strategies import DecoderState


class PrefillMesh:
    """The mesh a server prefills on, its program there and its copy of the weights."""

    def __init__(self, mesh: Mesh, decoding: Mesh | None, variables: Variables,
                 tables: HeldRows = NO_TABLES) -> None:
        spans = spanned(mesh)
        if spans != spanned(decoding):
            # Each process's requests reach the prefill mesh through the server's own steps, which the
            # processes take together only where the server's mesh spans them all.
            raise ValueError("a server prefills on a mesh over the processes its own mesh spans; place its "
                             "weights over the same processes as prefill_mesh")
        self.mesh, self.tables = mesh, tables
        """`tables`: the host tables the server holds, padded or not (`HeldRows`, row 19475), which the
        mesh holds at its own multiple of their rows (`on_mesh`)."""
        self.program = Dispatched(apart_program(), varying=Dispatched.APART)
        self.variables = self.copied(variables)
        self.workspace: int | None = None
        """The bytes its devices hold for a prefill's temporaries beside what the server keeps on them (its
        copy of the weights, and the decoding mesh's arrays on a device the meshes share), the least of every
        process's (`Programs.fitted`, `steps_room`), which every prefill traces under (`running`,
        `dew._cache.WORKSPACE`): its devices' own, which may be smaller GPUs than the decoding mesh's; None
        before the server sizes it."""
        self._narrow: dict[tuple[int, int], tuple] = {}
        """The shapes a dense cache's rows are cut to as they are lent, by their slots and their count."""

    @property
    def whole(self) -> NamedSharding:
        """Every device of the mesh holding an array whole."""
        return NamedSharding(self.mesh, P())

    def copied(self, variables: Variables) -> Variables:
        """A copy of a server's `variables` on the mesh, each host table at the mesh's multiple of its rows
        (`on_mesh`), an FP8 release's matrix laid for the server's devices moved as it lies where the mesh's
        devices split it alike, and where they split it otherwise moved whole and laid once for them
        (`fp8_moved_to`, `laid_fp8_shares`), where each prefill laid it anew (rows 21778, 21821)."""
        return laid_fp8_shares(on_mesh(fp8_moved_to(variables, self.mesh), self.mesh, self.tables))

    def lending(self, model: nn.Module, weights: Variables, rows: Rows, slots: int, count: int
                ) -> tuple[int, int | None, tuple | None]:
        """What `lent_rows` reads of `count` rows of a server's cache of `model` that go on over their first
        `slots` slots, as its static arguments."""
        placement = rows.placement
        if isinstance(rows, PagedRows):
            return placement.groups, rows.needed(slots), None
        assert isinstance(placement, Dense)
        if (slots, count) not in self._narrow:
            self._narrow[slots, count] = narrow_shapes(model, weights, placement, slots, count)
        return placement.groups, None, self._narrow[slots, count]

    def running(self) -> contextlib.AbstractContextManager:
        """The mesh's context: each weight whole on it (`FORWARD`), whether or not the decode has a mesh of
        its own, and its own room for a prefill's temporaries (`workspace`), never the decoding mesh's."""
        stack = contextlib.ExitStack()
        for context in (jax.set_mesh(self.mesh), whole(), placing(FORWARD), _cache.WORKSPACE(self.workspace)):
            stack.enter_context(context)
        return stack

    def _arguments(self, model: nn.Module, pad_id: int, placement: Placement, piece: Piece,
                   admission: Admission, progress: Progress, lent: DecoderState | None, *, shapes: bool
                   ) -> tuple:
        """What the program takes for `admission`'s pieces, prefilled as the step's `placement` would: its
        rows and what they are `lent` on the mesh, or with `shapes` those there, split over the mesh's row
        groups where they divide, else each device's all. An admission's own `prefilled` rows are what the
        program leaves, and none of what it takes."""
        split = admission.slots.shape[0] % row_groups(self.mesh) == 0
        there = NamedSharding(self.mesh, P(batch_axes(self.mesh) or None) if split else P())
        place = (functools.partial(_shaped, sharding=there) if shapes else
                 functools.partial(moved, sharding=there, present=True))
        placement = dataclasses.replace(
            placement, groups=row_groups(self.mesh) if split else 1, continuing=piece.continues, mixed=False,
            width=None, reach=None, alone=False)
        # A compile behind the steps holds no weight a release would free (row 19583).
        weights = shapes_of(self.variables) if shapes else self.variables
        return (model, weights, pad_id, placement, piece.slots,
                place(dataclasses.replace(admission, prefilled=None),
                      phase="an admission to the prefill mesh"), progress,
                None if lent is None else place(lent, phase="rows to the prefill mesh"))

    def prefilled(self, *call, onto: Sharding) -> tuple[DecoderState, jax.Array]:
        """The admitted rows' state once their pieces ran, and their real slots, placed `onto` the decoding
        rows (`Admission.prefilled`); `call` is `_arguments`'."""
        arguments = self._arguments(*call, shapes=False)
        with self.running():
            left = self.program(*arguments)
        return moved(left, onto, phase="prefilled rows to the decoding mesh", present=True)

    def prepared(self, *call) -> tuple[jax.stages.Compiled, int]:
        """The executable `prefilled` runs, compiled and not run, and the bytes each device of the mesh is
        sent for it, the admission and what its rows are lent."""
        *static, admission, progress, lent = self._arguments(*call, shapes=True)
        with self.running():
            executable = self.program.prepared(*static, admission, progress, lent)
        return executable, placed_bytes((admission, lent))

    def dropped(self, *call) -> None:
        """Keep no executable of `prepared`'s, which its next call compiles again (`Dispatched.dropped`)."""
        arguments = self._arguments(*call, shapes=True)
        with self.running():
            self.program.dropped(*arguments)

    def left(self, *call, onto: Sharding) -> tuple[DecoderState, jax.Array]:
        """The shapes of what `prefilled` returns (`Dispatched.left`), for the step that seats it to compile
        from."""
        arguments = self._arguments(*call, shapes=True)
        with self.running():
            left = self.program.left(*arguments)
        return _shaped(left, onto)


def _shaped[T](tree: T, sharding: Sharding, *, phase: str = "") -> T:
    """The shapes of `tree`, arrays or shapes, placed by `sharding` as `moved` places them."""
    del phase
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding), tree)
