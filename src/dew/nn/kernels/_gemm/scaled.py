"""A scaled product's selector (`gemm.BLOCKWISE_FP8`, `gemm.MXFP8`, `gemm.NVFP4_BLOCK_OP`): the case it reads
(`ScaledCase`) and its kernels, Rime's launch with its epilogue in it, Rime's launch storing its fp32 sums for
XLA's epilogue, and XLA's product (`scaled_op`)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

from dew.nn.kernels import generation, selection
from dew.nn.kernels.product import DECLARED

LAUNCHED = 'rime'
"""A scaled selector's first kernel, Rime's launch with its epilogue in it (`gemm.STEP_SCALED`)."""


@dataclasses.dataclass(frozen=True)
class ScaledCase:
    """A scaled product as its selector reads it (`gemm`'s `BLOCKWISE_FP8`, `MXFP8`, `NVFP4_BLOCK_OP`): why
    Rime's planner on an SM declines its launch (`declined`, its epilogue's program in it), and the refusal
    Rime's GEMMs give it where it is traced (`refusal`, asked once and only where its selector weighs them: no
    Rime lowering, no target naming Rime's GPU, or the planner's decline, `rows_dispatch.plan_refused`), None
    where they take it; why Rime's element programs do not say its epilogue (`untranslated`,
    `gemm._scaled_program`), None where they do or it has none; why the planner declines the launch storing
    its fp32 sums for XLA's epilogue (`summed`, `gemm.STEP_SCALED_SUMS`'s, its refusal `summed_refusal`), None
    where that launch is `declined`'s, no program in it; whether a launch sees its operands `whole`; and why
    Rime's launches compute no product the call declares (`declared`, `product.packed_declared`), None where
    they do."""

    declined: Callable[[str], str | None]
    untranslated: str | None = None
    summed: Callable[[str], str | None] | None = None
    whole: bool = True
    declared: str | None = None

    @functools.cached_property
    def refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return rows_dispatch.plan_refused(self.declined, "GEMM")

    @functools.cached_property
    def summed_refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return self.refusal if self.summed is None else rows_dispatch.plan_refused(self.summed, "GEMM")


def rime_declined(launch: Callable, *operands) -> Callable[[str], str | None]:
    """Why Rime's planner on an SM declines `launch` at `operands` (abstract, `gemm._abstract`), asked when
    called (`ScaledCase.declined`, `composites.verdict`, keyed by the launch itself: every layer's call alike
    asks once); None where it takes it."""
    from dew._rime import composites as rime

    return lambda sm: rime.verdict(sm, launch, launch, *operands)


def _rime_takes(product: str, kind: str = 'capability', *, summed: bool = False
                ) -> selection.Requirement[ScaledCase]:
    """A scaled selector's Rime kernel's one requirement: Rime's GEMMs take its launch, or the launch storing
    the fp32 sums where `summed`, its refusal Rime's (`ScaledCase.refusal`, `ScaledCase.summed_refusal`: its
    row the GEMM plan's where the planner declines) naming the `product`; `kind`, `selection.Requirement`'s
    (a 'handoff' passes a call naming Rime on to the op's next kernel, a 'capability' refuses it)."""
    def refused(case: ScaledCase) -> selection.Refusal | None:
        if not case.whole:
            return selection.Refusal('placement', f"a mesh axis splits {product}'s operands", 'ledger 1306')
        found = case.summed_refusal if summed else case.refusal
        return None if found is None else dataclasses.replace(
            found, detail=f"Rime's GEMMs do not take {product} here: {found.detail}")

    return selection.analysed('rime', refused, generation.INHERENT, kind)


_PROGRAM_SAID = selection.Requirement[ScaledCase](
    'program', lambda case: case.untranslated is None,
    lambda case: f"an epilogue Rime's element programs do not say, taken in XLA on the launch's fp32 sums: "
                 f"{case.untranslated}", 'ledger 19967', kind='handoff')
"""A scaled product's epilogue is Rime's element program in its launch (`ScaledCase.untranslated`), else
the launch stores its fp32 sums for XLA's epilogue (`gemm.STEP_SCALED_SUMS`, a handoff)."""


def scaled_op(choice: generation.Choice, product: str, kind: str = 'capability') -> selection.Op[ScaledCase]:
    """A scaled selector: its kernels, in order, Rime's launch, its epilogue in it (`gemm.STEP_SCALED`);
    Rime's launch storing its fp32 sums, XLA's epilogue on them (`gemm.STEP_SCALED_SUMS`); XLA's product.
    `product` and `kind` are its launches' requirement's (`_rime_takes`). It prefers the first, so a call its
    epilogue hands to the second, or that XLA takes, reports why in its route (`_launch_first`)."""
    kernels = (
        selection.Kernel[ScaledCase](LAUNCHED, (DECLARED, _rime_takes(product, kind), _PROGRAM_SAID),
                                     rime=True),
        selection.Kernel[ScaledCase]('rime_sums', (DECLARED, _rime_takes(product, kind, summed=True)),
                                     rime=True),
        selection.Kernel('xla', (), generic=True, portable=True))
    return selection.Op(choice, kernels, _launch_first)


def _launch_first(_: ScaledCase) -> str:
    """A scaled selector's preference (`scaled_op`), whose refusal another kernel's route then states."""
    return LAUNCHED
