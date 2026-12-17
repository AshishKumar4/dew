"""Dew: a GEMM launch's producer registers (`templates.gemm`): the rungs a tile's producer climbs where a
compile finds its kernel spilling, the recurrence's ladder (`resources.Producers.stepped`) on a GEMM's tile
(`tiling.Tiles.producers`), as `grouped_matmul`'s Mosaic launches derive and certify it."""

import dataclasses
from collections.abc import Iterator

from dew.nn.kernels import generation
from dew.nn.kernels.templates import refusals, resources
from dew.nn.kernels.templates.gemm import pricing, tiling


def _stated(op, ba, config: tiling.Tiles, top: int, target) -> tuple[dict[str, int] | None, bool]:
    """The stated producer cap `{op.KERNEL: cap}` where the consumers' model exceeds `top` (the cap leaving
    them their stated registers, `resources.stated_producer`), and whether starting above the floor fits
    (`False` when `stated_producer` is None). Either family's: a tensor-memory one's start (`started`), and a
    climb past a spilling least's first rung (`rungs`), where a warpgroup MMA's consumers, holding their
    accumulators, need more than the top's share and a producer more than the least."""
    regs = op.registers(ba, config, target)
    if regs is None or regs <= top:
        return None, True
    _, consumers, warpgroups = _roles(op, ba, config, target)
    cap = resources.stated_producer(regs, warpgroups, consumers, config.programs)
    return (None, False) if cap is None else ({op.KERNEL: cap}, True)


def _roles(op, ba, config: tiling.Tiles, target) -> tuple:
    """`config`'s family on `target`, its program's raised warpgroups (its consumers and a rewriting role,
    `op.rewritten`) and all its warpgroups (`mosaic.Family.warpgroups`: a producer's beside them)."""
    family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
    consumers = config.warpgroups + op.rewritten(ba, family)
    return family, consumers, family.warpgroups(consumers)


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
        family = pricing.family_of(config, ba.arguments['tokens'].dtype, target)
        if (config.producers.of(op.KERNEL) is not None
                or not family.tensor_columns(pricing.tile_columns(config, family), 1)):
            return config
        top = _top(op, ba, config, target)
        if top is None:
            return config
        stated, fits = _stated(op, ba, config, top, target)
        if not fits:
            return config
        stepped = config.producers.stepped({op.KERNEL: top}, stated)
        return config if stepped is None else dataclasses.replace(config, producers=stepped)


def _top(op, ba, config: tiling.Tiles, target=None) -> int | None:
    """The top of `config`'s producer's ladder, its program's entry share (`resources.entry_registers`),
    where its program has a producer, that producer gathers a step's rows (`mosaic.Family.gathers_rows`, a
    table among the call's) and its roles move registers at all (`resources.role_moves`); None elsewhere: a
    B200's tensor-memory launch of one consumer enters every role at the raise ceiling, where each
    setmaxnreg rung compiled the same program again (row 17326)."""
    target = op.launch_target() if target is None else target
    with generation.as_target(target):
        family, consumers, warpgroups = _roles(op, ba, config, target)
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
    nothing the last did not, its producer only fewer registers, so it is passed (row 17326)."""
    target = op.launch_target() if target is None else target
    with generation.as_target(target):
        top = _top(op, ba, config, target)
        if top is None or not _spilled(op, ba, config, target):
            return
        stated, _ = _stated(op, ba, config, top, target)
        _, consumers, _ = _roles(op, ba, config, target)
        last = None
        while (stepped := config.producers.stepped({op.KERNEL: top}, stated)) is not None:
            config = dataclasses.replace(config, producers=stepped)
            cap = stepped.of(op.KERNEL)
            raised = resources.raised_registers(consumers, config.programs, producer=cap)
            if cap is not None and last is not None and cap < last[0] and raised <= last[1]:
                continue
            last = None if cap is None else (cap, raised)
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
