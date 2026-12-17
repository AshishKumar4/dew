"""Dew: a GEMM launch's producer registers (`templates.gemm`): the rungs a tile's producer climbs where a
compile finds its kernel spilling, the recurrence's ladder (`resources.Producers.stepped`) on a GEMM's tile
(`tiling.Tiles.producers`), as `grouped_matmul`'s Mosaic launches derive and certify it."""

import dataclasses
from collections.abc import Iterator
from typing import NamedTuple

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic, refusals, resources
from dew.nn.kernels.templates.gemm import mosaic_gpu, pricing, tiling


class _Roles(NamedTuple):
    """A tile's family and its program's roles as its launch plans them (`grouped_mosaic._Mosaic._holds`):
    its raised warpgroups (its consumers and a rewriting role of the family's own, `mosaic_gpu.rewriters`)
    and all its warpgroups (`mosaic.Family.warpgroups`: a producer's beside them). Read once a ladder: a
    rung moves its producer's cap alone."""

    family: mosaic.Family
    consumers: int
    warpgroups: int


def _roles(op, ba, config: tiling.Tiles, target) -> _Roles:
    family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
    consumers = config.warpgroups + mosaic_gpu.rewriters(family, op.rewritten(ba, family))
    return _Roles(family, consumers, family.warpgroups(consumers))


def _stated(op, ba, config: tiling.Tiles, top: int, roles: _Roles, target
            ) -> tuple[dict[str, int] | None, bool]:
    """The stated producer cap `{op.KERNEL: cap}` where the consumers' model exceeds `top` (the cap leaving
    them their stated registers, `resources.stated_producer`), and whether starting above the floor fits
    (`False` when `stated_producer` is None). Either family's: a tensor-memory one's start (`started`), and a
    climb past a spilling least's first rung (`rungs`), where a warpgroup MMA's consumers, holding their
    accumulators, need more than the top's share and a producer more than the least."""
    regs = op.registers(ba, config, target)
    if regs is None or regs <= top:
        return None, True
    cap = resources.stated_producer(regs, roles.warpgroups, roles.consumers, config.programs)
    return (None, False) if cap is None else ({op.KERNEL: cap}, True)


def started(op, ba, config: tiling.Tiles, target=None) -> tiling.Tiles:
    """`config` with its producer at its ladder's top (`_top`) where it states no registers of its own yet and
    its consumers hold their accumulators in tensor memory (`mosaic.Issuer.tensor_columns`), so its first
    compile is its last: at setmaxnreg's least each of a B200's gathered launches spilled, its issue loop
    holding each step's row indices (row 6783: the input gradient had held at a constant, the kernel
    gradients spilled there), and at the top none did, its consumers' registers no
    accumulator's. Where the consumers hold theirs in registers (a warpgroup MMA's) a raise takes registers
    they hold, and the producer starts at the least: an H100's gathered kernel gradient at its entry share
    left its consumers too few registers, which spilled, and certified only after several compiles."""
    target = op.launch_target() if target is None else target
    with generation.as_target(target):
        # Its ladder's top read last: a derivation weighs each candidate's start (a 4B step's analyses read
        # it 28,000 times), most of them a warpgroup MMA's, whose consumers hold registers.
        roles = _roles(op, ba, config, target)
        if (config.producers.of(op.KERNEL) is not None
                or not roles.family.tensor_columns(pricing.tile_columns(config, roles.family), 1)):
            return config
        top = _top(ba, config, roles)
        if top is None:
            return config
        stated, fits = _stated(op, ba, config, top, roles, target)
        if not fits:
            return config
        stepped = config.producers.stepped({op.KERNEL: top}, stated)
        return config if stepped is None else dataclasses.replace(config, producers=stepped)


def _top(ba, config: tiling.Tiles, roles: _Roles) -> int | None:
    """The top of `config`'s producer's ladder, its program's entry share (`resources.entry_registers`),
    where its program has a producer, that producer gathers a step's rows (`mosaic.Family.gathers_rows`, a
    table among the call's) and its roles move registers at all (`resources.role_moves`); None elsewhere: a
    B200's tensor-memory launch of one consumer enters every role at the raise ceiling, where each
    setmaxnreg rung compiled the same program again (row 17326). Read under its launch's target."""
    family, consumers, warpgroups = roles
    gathers = (family.gathers_rows
               and any(table is not None for table in _tables(ba.arguments.get('gather'))))
    if (warpgroups <= consumers or not gathers
            or not resources.role_moves(family, warpgroups, consumers, None, config.programs)):
        return None
    return resources.entry_registers(warpgroups, config.programs)


def rungs(op, ba, config: tiling.Tiles, target=None) -> Iterator[tiling.Tiles]:
    """The tiles a refused `config`'s gathering producer (`_top`) steps through where a compile refused it
    with `op`'s kernel (`op.KERNEL`) spilling: its ladder below it in turn, the cap its consumers' model
    leaves the producer first where that model passes the top (`_stated`), then its top, then a setmaxnreg
    step lower each (`resources.Producers.stepped`), each the next rung's whether or not the last spilled,
    so certification asks them in turn, the first that holds taken (`tuning.KernelOp._climbed`); none where
    it gathers nothing (a spill beside a producer of TMA copies alone is its consumers', which a raise of
    the producer starves). The assembler, not a model, finds a producer's registers; the stated rung is the
    one a derivation's legality holds (`_Mosaic._refused`): an H100's fused gated paired launch at 128 x 128,
    its producer spilling at the least and its consumers' model 208, walked down from the top spilled at
    every rung to 128, held at 120 (consumers 192) and, past its model there, stepped down to 128 x 64. A
    rung below the last it gave whose consumers raise no higher (`resources.raised_registers`, in
    setmaxnreg's steps: an H100's two consumers gain a step at every second step of their producer's) holds
    nothing the last did not, its producer only fewer registers, so it is passed (row 17326); the refused
    tile's own stated cap the first such rung (row 17348: a tile refused at 152, its two consumers' 176, took
    144's 176 again)."""
    target = op.launch_target() if target is None else target
    with generation.as_target(target):
        roles = _roles(op, ba, config, target)
        top = _top(ba, config, roles)
        if top is None or not _spilled(op, ba, config, target):
            return
        stated, _ = _stated(op, ba, config, top, roles, target)

        def held(cap: int | None) -> tuple[int, int] | None:
            # The rung's producer cap and the registers its consumers raise to beside it.
            return None if cap is None else (cap, resources.raised_registers(roles.consumers, config.programs,
                                                                               producer=cap))

        last = held(config.producers.of(op.KERNEL))
        while (stepped := config.producers.stepped({op.KERNEL: top}, stated)) is not None:
            config = dataclasses.replace(config, producers=stepped)
            rung = held(stepped.of(op.KERNEL))
            if rung is not None and last is not None and rung[0] < last[0] and rung[1] <= last[1]:
                continue
            last = rung
            yield config


def settled(op, ba, config: tiling.Tiles, target=None) -> tiling.Tiles:
    """`config` started (`started`), then its ladder's rungs (`rungs`) while a compile refused each: the tile
    a derivation takes, refused (`refusals.refused`) where its ladder's foot spilled too."""
    target = op.launch_target() if target is None else target
    with generation.as_target(target):
        config = started(op, ba, config, target)
        for rung in rungs(op, ba, config, target):
            if not _spilled(op, ba, config, target):
                break
            config = rung
        return config


def _spilled(op, ba, config: tiling.Tiles, target=None) -> bool:
    """Whether a compile of this process refused `config`, `op`'s kernel spilling (`refusals.refused_at`)."""
    target = op.launch_target() if target is None else target
    refused = refusals.refused_at(op, ba, config, target)
    return any(kernel.startswith(op.KERNEL) for kernel in refused)

def _tables(gather) -> tuple:
    """A call's gather tables: a product's one, a kernel gradient's pair, none."""
    return () if gather is None else gather if isinstance(gather, tuple) else (gather,)
