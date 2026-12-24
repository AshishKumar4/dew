"""Dew: what kind of call a grouped product is (`Kind`: what it makes, `Made`), which the grouped selector
reads (`grouped_matmul.GroupedCase.kind`), and the receipts behind the cells other products' selectors
declare (the packed NVFP4 kernel's, `NVFP4_CELLS`; the adapted shift's, `ADAPTED_SHIFT_XLA_RECEIPTS`), each
as Dew's records name it."""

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


class PackedRows(enum.Enum):
    """An NVFP4 call's size as its receipts measure it (`gemm.PackedCase.cell`): decode-sized (at most
    `NVFP4_DECODE_ROWS` rows a matrix, the packed matrix's bytes its time) or a prefill."""

    DECODE = 'decode'
    PREFILL = 'prefill'


NVFP4_DECODE_ROWS = 64
"""The most rows each matrix of a decode-sized NVFP4 call multiplies (`gemm.PackedCase.rows`): the receipts'
largest decode row count, each timed on one matrix."""

PACKED_FASTER = ("Llama-3-8B's q/o, up and down projections at 1, 16 and 64 rows on an A100-SXM4-40GB, "
                 "CUPTI, arms rotated: the packed kernel faster than the matrix decoded once a call, in a "
                 "small fraction of its temporary memory; at 4096 rows slower, each row tile decoding the "
                 "matrix again")
"""The receipt behind the packed NVFP4 kernel's declared A100 cell (`NVFP4_CELLS`)."""
PACKED_FASTER_SM90 = ("Llama-3-8B's q/o, up and down projections at 1, 16 and 64 rows on a GH200, CUPTI, "
                      "arms rotated: the packed kernel faster than the matrix decoded once a call, in a "
                      "small fraction of its temporary memory; at 4096 rows slower, its stage decode "
                      "unhidden under the products")
"""The receipt behind the packed NVFP4 kernel's declared H100 cell (`NVFP4_CELLS`)."""

NVFP4_CELLS: dict[tuple[str, PackedRows], str] = {
    ('sm80', PackedRows.DECODE): PACKED_FASTER,
    ('sm90', PackedRows.DECODE): PACKED_FASTER_SM90,
}
"""The NVFP4 product's declared cells (`gemm.NVFP4`), (device generation, call size) to the receipt by which
the packed kernel runs them: a literal of them, which the selector reads and thresh's declared-set seam
registers (.thresh/thresh.cue)."""
