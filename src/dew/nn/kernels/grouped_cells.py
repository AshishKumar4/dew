"""Dew: what kind of call a grouped product is (`Kind`: what it makes, `Made`), which the grouped selector
reads (`grouped_matmul.GroupedCase.kind`), the receipts behind the cells other products' selectors declare
(the adapted shift's, `ADAPTED_SHIFT_XLA_RECEIPTS`), each as Dew's records name it, and the rows a matrix of
a decode-sized NVFP4 call multiplies (`NVFP4_DECODE_ROWS`)."""

import enum
from typing import NamedTuple


class Made(enum.Enum):
    """What a grouped call makes (`Kind`): a forward product, its input gradient (the matrix read transposed),
    or the matrices' kernel gradient, summed by the tensor cores or exactly (`exact_sums`)."""

    FORWARD = 'forward'
    INPUT_GRADIENT = 'input_gradient'
    KERNEL_GRADIENT = 'kernel_gradient'
    EXACT_KERNEL_GRADIENT = 'kernel_gradient exact'


class Kind(NamedTuple):
    """The kind of call a grouped product is (`grouped_matmul.GroupedCase.kind`): dense (one matrix, every
    row) or grouped, what it makes, FP8 operands (XLA's dot of them sums narrower than the FP8 contract holds,
    row 1625), rows gathered through a table or stored through one, and whether its call asks each depth
    step's partial added apart (`promoted`: a promoted product's `exact_sums`, an fp32 output asked above the
    default precision, row 15757)."""

    dense: bool
    made: Made
    fp8: bool = False
    gathered: bool = False
    scattered: bool = False
    promoted: bool = False

    def __str__(self) -> str:
        parts = (('fp8',) * self.fp8 + ('gathered',) * self.gathered + ('scattered',) * self.scattered
                 + ('promoted',) * self.promoted)
        return ' '.join(('dense' if self.dense else 'grouped', self.made.value, *parts))


ADAPTED_SHIFT_XLA_RECEIPTS: tuple[tuple[str, str], ...] = (
    ('sm103', "CUPTI on B300: adapted multi-source epilogue shift trails XLA departure formation"),
)


def adapted_shift_prefers_xla(generation_name: str) -> bool:
    """Whether a measured receipt records XLA departure formation ahead of the fused adapted-shift epilogue
    on `generation_name`."""
    return any(gen == generation_name for gen, _ in ADAPTED_SHIFT_XLA_RECEIPTS)


NVFP4_DECODE_ROWS = 64
"""The most rows each matrix of a decode-sized NVFP4 call multiplies (`gemm.PackedCase.decode_sized`): its
packed bytes, read once by Rime's GEMM, its time, where its matrix decoded whole is written and read again."""
