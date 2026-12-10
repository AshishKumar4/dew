"""Dew: what kind of call a grouped product is (`Kind`: what it makes, `Made`), which with the device's
generation is its cell in `grouped_matmul`'s selector (`grouped_matmul.DECLARED`), and the receipts that
timed the products holding cells (`MEASURED`, `SCOREBOARDS`), each as Dew's records name it. A cell is a
generation's, not an instruction family's: one family's generations part in speed against their references
(mma.sync's A100 forward at parity with XLA's dot where an A10's runs behind it), so a receipt is
evidence for the generation it ran on alone, and a generation no receipt timed takes the template (a
template replaces a reference route at parity)."""

import dataclasses
import enum
import functools
import math
from collections.abc import Callable, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation


class Made(enum.Enum):
    """What a grouped call makes (`Kind`): a forward product, its input gradient (the matrix read transposed),
    or the matrices' kernel gradient, summed by the tensor cores or exactly (`exact_sums`)."""

    FORWARD = 'forward'
    INPUT_GRADIENT = 'input_gradient'
    KERNEL_GRADIENT = 'kernel_gradient'
    EXACT_KERNEL_GRADIENT = 'kernel_gradient exact'


class Kind(NamedTuple):
    """The kind of call a grouped product is (`grouped_matmul.GroupedCase.kind`), which with the device's
    generation is its cell (`grouped_matmul.DECLARED`): dense (one matrix, every row) or grouped, what it
    makes, the operands no receipt of a 16-bit call times: FP8 ones (XLA's dot of them sums narrower than the
    FP8 contract holds, row 1625), rows gathered through a table or stored through one (no old route reads
    them); and, for a product a receipt timed on its generation (`MEASURED`: its matrix, a grouped product's
    each group's, over the rows it timed), that matrix's `[in, out]` extents and the rows the receipt timed
    (`span`), a cell of its own, which the receipt's winner for it holds (None for every other product, the
    kind's cell)."""

    dense: bool
    made: Made
    fp8: bool = False
    gathered: bool = False
    scattered: bool = False
    matrix: tuple | None = None
    formed: bool = False
    """Whether its left operand is formed by a prologue the kernel runs tile by tile (a norm's normalization
    the algebra's recognition fused into the product, `fused_gemm`), its call one that reads the rows the
    prologue forms them from: a forward's or a kernel gradient's, a cell of its own where a receipt timed one
    (`MEASURED`)."""
    epilogued: bool = False
    """Whether an epilogue the kernel runs tile by tile writes its output from the product's (the elementwise
    consumers the algebra's recognition fused into it, `fused_gemm`: a convert, a residual's adds), its call
    one that writes no product for them to read back: a forward's, a cell of its own where a receipt timed
    one so (`EPILOGUED`), a formed call's its formed cell's."""
    together: bool = False
    """Whether it is several products in one launch: matrices side by side (`gmm_call`'s `beside`, a layer's
    query, key and value), or their input gradient's products chained over their joined depths (`chained`),
    a cell of its own, which no one product's receipt times (the ordinary
    products' cells stood for them); its `matrix` their geometry where a receipt timed them (`TOGETHER`: the
    launch's form, the shared extent and each product's width in the launch's order)."""
    span: tuple[int, int] | None = None
    """The fewest and most rows the receipt timing its `matrix` timed (`Timed.span`): one matrix's products
    over another receipt's rows are a cell of their own (the 4B's up input gradient: the template's at 24,576
    tokens, XLA's at 8,192), None where no receipt timed it."""
    promoted: bool = False
    """Whether its call asks each depth step's partial added apart (a promoted product's `exact_sums`: an
    fp32 output asked above the default precision): a cell no declaration holds, its route its precision's,
    the template's wherever it takes the call (XLA's dot sums 16-bit products as the tensor cores do), never
    a receipt's speed (row 15757)."""

    def __str__(self) -> str:
        parts = (('fp8',) * self.fp8 + ('gathered',) * self.gathered + ('scattered',) * self.scattered
                 + ('formed',) * self.formed + ('epilogued',) * self.epilogued
                 + ('together',) * self.together + ('promoted',) * self.promoted)
        rows = () if self.span is None else (f'at {self.span[0]}-{self.span[1]} rows',)
        timed = () if self.matrix is None else ('x'.join(map(str, self.matrix)), *rows)
        return ' '.join(('dense' if self.dense else 'grouped', self.made.value, *parts, *timed))


FOUR_B = ((2560, 9216), (9216, 2560), (2560, 1024), (2560, 64))
"""Qwen3.5-4B's dense projections' matrices `[in, out]`: its MLP's up and down, its attention's key, its
gated delta net's gates, which a GH200's and a B200's receipts timed at 24,576 tokens, each product of each.
A whole 4B step's A/B speaks for none of these cells alone: the MLP products its trace-time route launched
ran on the template, the step at parity with cuBLASLt in aggregate, not cell by cell, while its other
products, the key's and the gates' among them, stayed XLA's dot in both arms (the program pass routed no
rank-3 product until row 16004)."""

SUMS = ((128, 256), 'float32')
"""The fp32 sums a declared epilogue's program is stated at (`Epilogue`): a tile's, its rows and columns
apart, so a side's extents state which of them it spans."""


@dataclasses.dataclass(frozen=True)
class Epilogue:
    """An epilogue a receipt timed (`Timed.epilogue`), as the program it ran: `consumer(values, acc)` over its
    `sides` (each `(shape, dtype)`, at `SUMS`' extents) and the product's fp32 sums, keyed by what it computes
    (`form`) as `fused_gemm` states a live call's epilogue (`fused_gemm.stated_epilogue`,
    `hooks.consumer_form`): one statement for both, so a call's cell is the arithmetic its receipt timed."""

    consumer: Callable
    sides: tuple = ()

    @functools.cached_property
    def form(self) -> tuple:
        """What the program computes, as a fused call's epilogue states it."""
        from dew.nn.kernels import fused_gemm

        sides = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in self.sides)
        return _stated(lambda: fused_gemm.stated_epilogue(self.consumer, sides, jax.ShapeDtypeStruct(*SUMS)))


@dataclasses.dataclass(frozen=True)
class Prologue:
    """A prologue a receipt timed (`Timed.prologues`), as the producer that formed its rows:
    `producer(values)` over `values` (each `(shape, dtype)`, the rows first), keyed by what its stage computes
    (`form`) as `fused_gemm` states a live call's prologue (`fused_gemm.stated_prologue`,
    `hooks.prologue_form`)."""

    producer: Callable
    values: tuple

    @functools.cached_property
    def form(self) -> tuple:
        """What the producer's stage computes, as a fused call's prologue states it."""
        from dew.nn.kernels import fused_gemm

        values = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in self.values)
        return _stated(lambda: fused_gemm.stated_prologue(self.producer, values))


class Timed(NamedTuple):
    """The products a kind's receipts timed (`MEASURED`): of these `matrices` `[in, out]`, over `rows`
    from `fewest` to `most` tokens, of operands of `dtype` (the arithmetic it timed: a float32 call's TF32
    kernel is no bf16 receipt's). A receipt is evidence for the products it measured alone: a product of
    another matrix, or of one of these over rows outside them, takes its kind's cell (row 6794: the 4B
    key's cells, timed at 24,576 tokens, took a fine-tune's key and value products at 2,048, whose 216
    template launches a step ran its dense products well behind cuBLAS's alone)."""

    matrices: frozenset[tuple]
    fewest: int
    most: int
    dtype: str = 'bfloat16'
    stored: str | None = None
    """The output's dtype it timed, which a launch's staging and memory read; None where its record states
    none."""
    epilogue: Epilogue | None = None
    """The epilogue its products' launch ran (`Epilogue`); None where it timed none."""
    prologues: frozenset[Prologue] | None = None
    """The prologues forming its products' rows it holds for (`Prologue`); None where it timed the rows as
    given."""

    def holds(self, matrix: tuple, rows: int, dtype: str = 'bfloat16', stored: str | None = None,
              epilogue: tuple | None = None, prologue: tuple | None = None) -> bool:
        """Whether a product of `matrix` over `rows` tokens of `dtype` operands, its rows formed by a prologue
        stating `prologue`, stored in `stored` through an epilogue stating `epilogue` (`hooks.consumer_form`,
        `hooks.prologue_form`, where these receipts timed one), is one these receipts timed."""
        return (matrix in self.matrices and self.fewest <= rows <= self.most and dtype == self.dtype
                and self.stored in (None, stored)
                and (self.epilogue is None or self.epilogue.form == epilogue)
                and (self.prologues is None or any(each.form == prologue for each in self.prologues)))

    @property
    def span(self) -> tuple[int, int]:
        """The rows these receipts timed, a cell's (`Kind.span`)."""
        return self.fewest, self.most


NORMED_08B = ((1024, 4096 + 512 + 512), (1024, 2 * 3584))
"""Qwen3.5-0.8B's normed projections its receipt timed (`NORMED_08B_TIMED`): the attention input norm
before the joined query (doubled by its output gate), key and value, and the MLP's norm before gate and up,
`[in, out]`."""

NORMED_4B_8B = ((2560, 8192 + 1024 + 1024), (2560, 2 * 9216), (4096, 4096 + 1024 + 1024), (4096, 2 * 14336))
"""Qwen3.5-4B's and Llama-3.1-8B's normed projections a GH200's receipts timed (`GH200_NORMED`): each's
joined query (the 4B's doubled by its output gate), key and value, and its gate and up, `[in, out]`."""

NORMED_08B_TIMED = ("an A100 and a GH200, a training step's forward and backward over 4 x 3072 rows of bf16: "
                    "the norm in the template's prologue faster than the fused norm kernel then XLA's dot, "
                    "at the attention norm before q/k/v and at the MLP norm before gate/up")
PROJECTIONS = {
    'llama-3-8b qkv': (4096, 6144), 'llama-3-8b o': (4096, 4096), 'llama-3-8b gate_up': (4096, 28672),
    'llama-3-8b down': (14336, 4096), 'qwen3-8b gate_up': (4096, 24576), 'qwen3-8b down': (12288, 4096),
    'qwen3-32b qkv': (5120, 10240), 'qwen3-32b gate_up': (5120, 51200), 'qwen3-32b down': (25600, 5120),
    'llama-3-70b down': (28672, 8192), 'qwen3.5-4b up': (2560, 9216), 'qwen3.5-4b down': (9216, 2560),
    'qwen3.5-4b key': (2560, 1024)}
"""The scoreboard's dense projections (`SCOREBOARDS`), each its matrix `[in, out]`: the 13 projections the
GEMM scoreboard times at 8,192 tokens."""

Ranged = tuple[float, float, float]
"""A route's times over a receipt's rounds, in milliseconds: the least, the median and the most."""

STORED = {Made.FORWARD: 'bfloat16', Made.INPUT_GRADIENT: 'bfloat16', Made.KERNEL_GRADIENT: 'float32'}
"""The output dtype the dense receipts' products store (`SCOREBOARDS`, `FOUR_B_CELLS`): bf16 forwards and
input gradients from bf16 operands, fp32 kernel gradients (the scoreboard's harness, gemm_cells; the
4B's dW into fp32, records/scoreboard.md)."""

TEMPLATE, REFERENCE = 'mosaic', 'xla'
"""The routes a scoreboard's cell goes to (`Scoreboard.winner`), by the grouped selector's kernels' names."""


class Reference(NamedTuple):
    """The build a receipt timed its reference route against: Dew's jaxlib and the cuBLAS JAX's CUDA plugin
    loaded (`dew._devices.cublas_version`, 12.9.2 as 120902). A receipt outlives its reference: a faster
    cuBLAS turns a template's win into a loss (GH200 cells an older build gave the template lost at
    0.12.2.post9's, `GH200_DENSE`), so each cell states the build it holds for (`stale`)."""

    jaxlib: str
    cublas: int | None


def installed() -> Reference:
    """The build this process runs (`Reference`): its jaxlib, and the cuBLAS its CUDA plugin loads (None
    where it has none)."""
    from importlib.metadata import version

    from dew._devices import cublas_version

    return Reference(version("jaxlib"), cublas_version())


class Timing(NamedTuple):
    """One product a receipt timed, the one record its cell is recognized by (`MEASURED`, `Kind.span`) and
    declared from (`grouped_matmul.DECLARED`): its `generation`, what it `made`, its `matrix` `[in, out]`,
    whether a prologue formed its rows (`formed`) and an epilogue wrote its output (`epilogued`), the rows and
    arithmetic it was timed at (`timed`), the route that won it (`winner`), the receipt (`evidence`) and the
    build its reference ran (`reference`; None where the receipt recorded none)."""

    generation: str
    made: Made
    matrix: tuple[int, int]
    timed: Timed
    winner: str
    evidence: str
    formed: bool = False
    epilogued: bool = False
    reference: Reference | None = None
    ratio: float | None = None
    """The template's median over its reference's (XLA's dot, a grouped forward's CUTLASS) it timed, None
    where its receipt states none."""
    dense: bool = True
    """Whether it timed one matrix over every row, or a grouped product's (its `matrix` each group's)."""


class Scoreboard(NamedTuple):
    """One receipt's dense products on one GPU `generation` at `rows` tokens, the template against XLA's dot
    (cuBLAS/cuBLASLt, compiled and autotuned on the GPU), each product's routes' rounds and their compiled
    programs' temporaries (`times`: by what it made, each projection's template's then XLA's `Ranged`, then
    the two temporaries' bytes), and the receipt (`evidence`). A product is at parity where the template's
    median is within `generation.PARITY` of XLA's, holding no more temporaries (`at_parity`:
    kernel-templates.md §1, compute time and peak memory); a kind takes the template whole only
    once every product it timed is (a template replaces a reference route at parity), and keeps XLA's dot
    otherwise, its lagging products its derivation's to climb (`winner`), its products at
    parity the template's, each a cell of its own over the receipt's rows (`timings`)."""

    generation: str
    rows: int
    evidence: str
    times: Mapping[Made, Mapping[str, tuple[Ranged, Ranged, tuple[int, int]]]]
    reference: Reference | None = None
    """The build its reference ran (`Reference`), each of its timings'; None where it recorded none."""

    def geomean(self, made: Made) -> float:
        """The geometric mean of the template's median over XLA's at each product making `made`."""
        ratios = [template[1] / reference[1] for template, reference, _ in self.times[made].values()]
        return math.exp(sum(map(math.log, ratios)) / len(ratios))

    def at_parity(self, made: Made, projection: str) -> bool:
        """Whether the template at `projection` making `made` is at parity with XLA's dot: its median over
        XLA's within `generation.PARITY` and its program's temporaries (its workspace among them) no more
        than XLA's, both measured. Overlapping timings do not establish parity: a retime's rounds overlapped
        at a GH200's Qwen3-32B qkv kernel gradient whose median ran behind XLA's past parity
        (kernel-templates.md §7)."""
        template, reference, (held, theirs) = self.times[made][projection]
        return template[1] <= generation.PARITY * reference[1] and held <= theirs

    def winner(self, made: Made) -> str:
        """The route a kind making `made` takes: `TEMPLATE` where every product it timed is at parity
        (`at_parity`), else `REFERENCE`."""
        return TEMPLATE if all(self.at_parity(made, name) for name in self.times[made]) else REFERENCE

    def why(self, made: Made, projection: str | None = None) -> str:
        """The receipt's reading for `projection`'s cell, or for its kind's where None."""
        if projection is None:
            behind = sum(not self.at_parity(made, name) for name in self.times[made])
            return (f"{self.evidence}: the template behind XLA's dot at {behind} of {len(self.times[made])} "
                    f"projections at {self.rows} tokens, in time or temporaries (geomean "
                    f"{self.geomean(made):.3f}x)")
        template, reference, (held, theirs) = self.times[made][projection]
        apart = 'every round faster' if template[2] < reference[0] else 'rounds overlapping'
        return (f"{self.evidence}: {projection} the template {template[1] / reference[1]:.3f}x XLA's dot "
                f"({template[1]:.4f} against {reference[1]:.4f} ms, {apart}; temporaries {held} against "
                f"{theirs} bytes)")

    def timings(self) -> tuple[Timing, ...]:
        """Each product it timed (`Timing`), the template's where at parity, XLA's otherwise."""
        return tuple(Timing(self.generation, made, PROJECTIONS[name],
                            Timed(frozenset({PROJECTIONS[name]}), self.rows, self.rows, stored=STORED[made]),
                            TEMPLATE if self.at_parity(made, name) else REFERENCE, self.why(made, name),
                            reference=self.reference, ratio=template[1] / reference[1])
                     for made, projections in self.times.items()
                     for name, (template, reference, _) in projections.items())


A100_SCOREBOARD = Scoreboard('sm80', 8192, "an A100-SXM4-40GB, XLA compiled and autotuned on the GPU", {
    Made.FORWARD: {
        'qwen3.5-4b key': ((0.2224, 0.2227, 0.2229), (0.2147, 0.2147, 0.2149), (0, 0)),
        'llama-3-8b o': ((1.2649, 1.2651, 1.2658), (1.2252, 1.2253, 1.2254), (0, 0)),
        'llama-3-8b qkv': ((1.9145, 1.9147, 1.9154), (1.9482, 1.9818, 1.9879), (0, 0)),
        'qwen3.5-4b up': ((1.8148, 1.8154, 1.8163), (1.8159, 1.8175, 1.8191), (0, 0)),
        'qwen3.5-4b down': ((1.7753, 1.7755, 1.7759), (1.6908, 1.6911, 1.6913), (0, 0)),
        'qwen3-32b qkv': ((3.9536, 3.9547, 3.9553), (3.8332, 3.8374, 3.8406), (0, 0)),
        'qwen3-8b down': ((3.7208, 3.7217, 3.7225), (3.6114, 3.6156, 3.6168), (0, 0)),
        'llama-3-8b down': ((4.3310, 4.3314, 4.3333), (4.2492, 4.2813, 4.2859), (0, 0)),
        'qwen3-8b gate_up': ((7.4923, 7.4951, 7.4963), (8.2202, 8.2209, 8.2237), (0, 805306624)),
        'qwen3-32b down': ((9.6919, 9.6925, 9.6940), (9.2246, 9.2283, 9.2345), (0, 0)),
        'llama-3-8b gate_up': ((8.7250, 8.7284, 8.7296), (9.5830, 9.5874, 9.5886), (0, 939524352)),
        'llama-3-70b down': ((17.1798, 17.1941, 17.2059), (16.3624, 16.3626, 16.3764), (0, 0)),
        'qwen3-32b gate_up': ((19.4758, 19.4830, 19.4869), (20.7995, 20.8091, 20.8232), (0, 1677721856)),
    },
    Made.INPUT_GRADIENT: {
        'qwen3.5-4b key': ((0.2340, 0.2344, 0.2349), (0.2239, 0.2243, 0.2245), (0, 0)),
        'llama-3-8b o': ((1.3573, 1.3580, 1.3586), (1.2392, 1.2398, 1.2400), (0, 0)),
        'llama-3-8b qkv': ((2.0158, 2.0167, 2.0170), (1.8564, 1.8593, 1.8665), (0, 0)),
        'qwen3.5-4b up': ((1.8075, 1.8077, 1.8104), (1.7154, 1.7156, 1.7219), (0, 0)),
        'qwen3.5-4b down': ((1.9071, 1.9080, 1.9088), (1.8739, 1.8747, 1.8753), (0, 0)),
        'qwen3-32b qkv': ((4.0035, 4.0097, 4.0104), (3.8142, 3.8252, 3.8264), (0, 0)),
        'qwen3-8b down': ((3.9205, 3.9212, 3.9216), (3.8102, 3.8180, 3.8207), (0, 0)),
        'llama-3-8b down': ((4.5875, 4.5890, 4.5896), (4.4804, 4.4823, 4.4863), (0, 0)),
        'qwen3-8b gate_up': ((7.9127, 7.9198, 7.9216), (7.3331, 7.3425, 7.3478), (0, 134217984)),
        'qwen3-32b down': ((10.1041, 10.1043, 10.1090), (10.5273, 10.5300, 10.5359), (0, 838861056)),
        'llama-3-8b gate_up': ((9.2100, 9.2122, 9.2124), (8.7936, 8.7952, 8.7967), (0, 134217984)),
        'llama-3-70b down': ((17.8228, 17.8280, 17.8310), (17.8540, 17.8571, 17.8617), (0, 939524352)),
        'qwen3-32b gate_up': ((29.9618, 30.2808, 35.7339), (19.0651, 19.0673, 19.0764), (0, 167772416)),
    },
    Made.KERNEL_GRADIENT: {
        'qwen3.5-4b key': ((0.3050, 0.3053, 0.3053), (0.2909, 0.2911, 0.2917), (0, 46137600)),
        'llama-3-8b o': ((1.4180, 1.4183, 1.4186), (1.3684, 1.3693, 1.3699), (0, 71303424)),
        'llama-3-8b qkv': ((2.1240, 2.1243, 2.1252), (1.9759, 1.9765, 1.9771), (0, 71303424)),
        'qwen3.5-4b up': ((2.0046, 2.0050, 2.0051), (1.8309, 1.8322, 1.8326), (0, 46137600)),
        'qwen3.5-4b down': ((1.9968, 1.9973, 1.9980), (1.9903, 1.9907, 1.9914), (0, 155189504)),
        'qwen3-32b qkv': ((4.2638, 4.2648, 4.2650), (3.8879, 3.8889, 3.8894), (0, 88080640)),
        'qwen3-8b down': ((4.0862, 4.0867, 4.0881), (3.9270, 3.9270, 3.9285), (0, 205521152)),
        'llama-3-8b down': ((4.7754, 4.7768, 4.7796), (4.5889, 4.5892, 4.5904), (0, 239075584)),
        'qwen3-8b gate_up': ((8.0055, 8.0066, 8.0076), (7.2275, 7.2311, 7.2317), (0, 71303424)),
        'llama-3-8b gate_up': ((9.3850, 9.3855, 9.3877), (8.4450, 8.4454, 8.4459), (0, 71303424)),
        'qwen3-32b down': ((10.5439, 10.5595, 10.5661), (9.9708, 9.9752, 9.9781), (0, 423624960)),
        'llama-3-70b down': ((18.6177, 18.6187, 18.6195), (17.2770, 17.2828, 17.2841), (0, 473956608)),
        'qwen3-32b gate_up': ((20.9652, 20.9672, 20.9758), (18.6990, 18.7110, 18.7178), (0, 88080640)),
    },
})
G4_SCOREBOARD = Scoreboard('sm120', 8192, (
    "an RTX PRO 6000, XLA's cuBLASLt compiled and tuned at run, Mosaic temporaries zero in every cell"), {
    Made.FORWARD: {
        'qwen3.5-4b key': ((0.1622, 0.1623, 0.1712), (0.1238, 0.1253, 0.1254), (0, 67109120)),
        'llama-3-8b o': ((0.7560, 0.7591, 0.8002), (0.7976, 0.7994, 0.8024), (0, 134217984)),
        'llama-3-8b qkv': ((1.0876, 1.0907, 1.1571), (1.2345, 1.2378, 1.2398), (0, 201326848)),
        'qwen3.5-4b up': ((1.0337, 1.0373, 1.0426), (1.2792, 1.2814, 1.2816), (0, 301990144)),
        'qwen3.5-4b down': ((1.1769, 1.1781, 1.1790), (0.9719, 0.9749, 0.9766), (0, 83886336)),
        'qwen3-32b qkv': ((2.1797, 2.1901, 2.1982), (2.3549, 2.3651, 2.3682), (0, 335544576)),
        'qwen3-8b down': ((2.2458, 2.2531, 2.2608), (2.1401, 2.1462, 2.1500), (0, 134217984)),
        'llama-3-8b down': ((2.6260, 2.6348, 2.6490), (2.4570, 2.4687, 2.4771), (0, 134217984)),
        'qwen3-8b gate_up': ((4.2623, 4.2911, 4.3010), (4.6218, 4.6366, 4.6434), (0, 805306624)),
        'qwen3-32b down': ((5.6739, 5.6994, 5.7462), (5.4109, 5.4420, 5.4565), (0, 167772416)),
        'llama-3-8b gate_up': ((4.7642, 4.7911, 4.8059), (5.4014, 5.4241, 5.4348), (0, 939524352)),
        'llama-3-70b down': ((9.5527, 9.7053, 9.7926), (9.5253, 9.5928, 9.6273), (0, 268435712)),
        'qwen3-32b gate_up': ((10.4970, 10.5961, 10.6213), (11.4706, 11.5115, 11.5324), (0, 1677721856)),
    },
    Made.INPUT_GRADIENT: {
        'qwen3.5-4b key': ((0.1577, 0.1580, 0.1691), (0.1648, 0.1653, 0.1658), (0, 83886336)),
        'llama-3-8b o': ((0.8628, 0.8641, 0.9333), (0.7984, 0.8004, 0.8033), (0, 134217984)),
        'llama-3-8b qkv': ((1.3132, 1.3141, 1.4222), (1.1479, 1.1528, 1.1542), (0, 134217984)),
        'qwen3.5-4b up': ((1.3074, 1.3094, 1.3604), (0.9932, 0.9957, 1.0000), (0, 83886336)),
        'qwen3.5-4b down': ((1.2790, 1.2829, 1.2879), (1.2824, 1.2836, 1.2849), (0, 301990144)),
        'qwen3-32b qkv': ((2.5545, 2.5590, 2.5679), (2.1578, 2.1667, 2.1724), (0, 167772416)),
        'qwen3-8b down': ((2.5311, 2.5356, 2.5383), (2.3866, 2.3999, 2.4047), (0, 402653440)),
        'llama-3-8b down': ((2.6487, 2.6531, 2.6596), (2.7923, 2.8027, 2.8082), (0, 469762304)),
        'qwen3-8b gate_up': ((5.0740, 5.0961, 5.1144), (4.1435, 4.1596, 4.1735), (0, 134217984)),
        'qwen3-32b down': ((6.1353, 6.2071, 6.2227), (6.1342, 6.1646, 6.1800), (0, 838861056)),
        'llama-3-8b gate_up': ((5.9237, 5.9571, 5.9774), (4.8127, 4.8292, 4.8473), (0, 134217984)),
        'llama-3-70b down': ((10.3924, 10.7502, 10.7762), (10.3651, 10.4209, 10.4508), (0, 939524352)),
        'qwen3-32b gate_up': ((12.4375, 12.8176, 13.0801), (10.7801, 10.8181, 10.8754), (0, 167772416)),
    },
    Made.KERNEL_GRADIENT: {
        'qwen3.5-4b key': ((0.1363, 0.1373, 0.1442), (0.1145, 0.1149, 0.1150), (0, 33554688)),
        'llama-3-8b o': ((0.7616, 0.7624, 0.8069), (0.7107, 0.7125, 0.7131), (0, 33554688)),
        'llama-3-8b qkv': ((1.1930, 1.1956, 1.2005), (1.0197, 1.0234, 1.0251), (0, 33554688)),
        'qwen3.5-4b up': ((1.1753, 1.1769, 1.1780), (0.9652, 0.9698, 0.9721), (0, 33554688)),
        'qwen3.5-4b down': ((1.0197, 1.0222, 1.0238), (0.9494, 0.9518, 0.9533), (0, 33554688)),
        'qwen3-32b qkv': ((2.2500, 2.2564, 2.2615), (2.0559, 2.0658, 2.0696), (0, 33554688)),
        'qwen3-8b down': ((2.2310, 2.2372, 2.2433), (2.0245, 2.0298, 2.0337), (0, 33554688)),
        'llama-3-8b down': ((2.4988, 2.5101, 2.5132), (2.2532, 2.2595, 2.2636), (0, 33554688)),
        'qwen3-8b gate_up': ((4.2950, 4.3076, 4.3320), (3.8300, 3.8497, 3.8580), (0, 33554688)),
        'qwen3-32b down': ((5.4806, 5.5106, 5.5276), (5.2102, 5.2303, 5.2488), (0, 33554688)),
        'llama-3-8b gate_up': ((4.9462, 4.9736, 4.9839), (4.4934, 4.5161, 4.5234), (0, 33554688)),
        'llama-3-70b down': ((9.6081, 9.6497, 9.7147), (9.3029, 9.3392, 9.3631), (0, 33554688)),
        'qwen3-32b gate_up': ((10.6364, 10.7223, 10.7636), (10.2803, 10.3363, 10.3568), (0, 33554688)),
    },
})
SCOREBOARDS = (A100_SCOREBOARD, G4_SCOREBOARD)
"""The receipts timing a generation's dense projections against XLA's dot, each kind XLA's until every
product it timed is at parity, its products at parity the template's (`Scoreboard`): an A100's and an RTX
PRO 6000's at 8,192 tokens (records/scoreboard.md's GEMM rows). The GH200's, re-timed at today's cuBLAS, is
`GH200_DENSE`'s."""

BEHIND = {
    'sm86': ("an A10, XLA tuned on the GPU: the template "
             "1.277x, 1.583x and 1.488x XLA's dot (forward, input and kernel gradient, medians of 13 "
             "projections at 8192 tokens)"),
    'sm89': ("an L4, XLA tuned on the GPU: the template 1.211x, "
             "1.445x and 1.214x XLA's dot (forward, input and kernel gradient, medians of 13 projections at "
             "8192 tokens)")}
"""The generations whose dense products the template runs behind XLA's dot at every kind, by kind alone,
each with its receipt: each times the scoreboard's 13 projections (`PROJECTIONS`), as a scoreboard's kinds
are (`Scoreboard.winner`), its cells too noisy to part."""

V5E_TIMED_BY = ("row 10152's TPU GEMM cells: a Colab TPU v5e's wall medians of the template's and XLA's "
                "calls at 8192 tokens, bf16 forwards and input gradients, the kernel gradients into fp32")
V5E_TIMED = {
    Made.FORWARD: {(2560, 9216): 1.573, (9216, 2560): 1.253, (2560, 1024): 1.421},
    Made.INPUT_GRADIENT: {(2560, 9216): 1.252, (9216, 2560): 1.566, (2560, 1024): 1.813},
    Made.KERNEL_GRADIENT: {(2560, 9216): 1.390, (9216, 2560): 1.399, (2560, 1024): 1.226, (4096, 4096): 1.209,
                           (4096, 28672): 1.219, (12288, 4096): 1.218, (5120, 10240): 1.196}}
"""A TPU v5e's dense products its receipt timed (`V5E_TIMED_BY`), the template's time over XLA's dot's by
what each makes and its matrix `[in, out]`: Qwen3.5-4B's up, down and key projections at 8,192 tokens, and
Llama-3-8B's o and gate_up, Qwen3-8B's down and Qwen3-32B's qkv kernel gradients there, each a cell of its
own XLA's dot holds over the rows timed; a product it did not time (another matrix, those at
other rows, another arithmetic) takes the template (kernel-templates.md §7: a receipt is evidence for the
shapes it measured, where these three had declared every v5e dense kind XLA's)."""

CUTLASS_A100 = ("an A100-SXM4-40GB, role-swapped pairs: the template in aggregate behind CUTLASS's grouped "
                "forward on Qwen3-30B-A3B's, Mixtral's and GPT-OSS-20B's grouped MoE rows, and again when "
                "re-timed")
"""The A100's grouped forward, which CUTLASS's launches hold (row 5623)."""
CUTLASS_A10 = ("an A10, XLA tuned on the GPU: the template behind CUTLASS's grouped forward on "
               "Qwen3-30B-A3B's down and up and GPT-OSS-20B's up, their outputs bitwise alike")
"""The A10's grouped forward, which CUTLASS's launches hold (row 15444)."""
CUTLASS_FORWARD = {'sm80': CUTLASS_A100, 'sm86': CUTLASS_A10}
"""The generations whose grouped forward CUTLASS's launches hold, each with its receipt
(`grouped_matmul._declared`)."""
CUTLASS_A100_TIMED: dict[tuple[int, int], tuple[int, float]] = {
    (4096, 14336): (16384, 0.795), (14336, 4096): (16384, 1.090), (2048, 768): (65536, 1.193),
    (768, 2048): (65536, 1.090), (2880, 2880): (32768, 1.244)}
"""`CUTLASS_A100`'s grouped forwards by each group's matrix `[in, out]`: the routed rows it timed and the
template's median over CUTLASS's (Mixtral's up and down over 8 experts, Qwen3-30B-A3B's over 128,
GPT-OSS-20B's up over 32), each a cell of those rows (`timings`): the template's where at parity, the kind's
CUTLASS past it."""

FOUR_B_TIMED = Timed(frozenset(FOUR_B), 24576, 24576)
"""The rows the GH200's and the B200's receipts timed the 4B's projections at (`FOUR_B_CELLS`): 24,576
tokens each, no other count, so the cells hold there alone and a product over other rows takes its kind's
route (kernel-templates.md §1: a cell over its timed rows; row 13167's audit: 24,576 to 49,152 claimed,
32,768 never timed; 49,152 a whole step's, not each product's)."""

def _rms_normed(values):
    """An RMS norm of bf16 rows by its weight, its statistics in fp32, as the formed receipts' models produce
    a projection's rows: the portable arithmetic (`precision.rms_statistics`, `rms_weighted`), no norm
    kernel selected (a receipt's form is no route's)."""
    from dew.nn.precision import rms_statistics, rms_weighted

    rows, weight = values
    widened = rows.astype(jnp.float32)
    return rms_weighted(widened, rms_statistics(widened, 1e-6)[1], weight=weight).astype(jnp.bfloat16)


def _stated(state: Callable) -> tuple:
    """A receipt's hook's form as `state()` traces it under the receipts' own settings, whatever scope first
    asks for it: the algebra pass's and the run's numerics' defaults (`dew._cache.Passes`,
    `generation.numerics`), which every fused call's form is stated under where a cell matches it."""
    from dew import _cache
    from dew.nn.numerics import Numerics

    with _cache.ALGEBRA(_cache.Passes()), generation.run_precision(Numerics()):
        return state()


NORM_APPLIES = frozenset({Prologue(_rms_normed, (((128, 256), 'bfloat16'), ((256,), weight)))
                          for weight in ('bfloat16', 'float32')})
"""An RMS norm's apply in a bf16 product's prologue as the formed receipts timed it (`NORMED`,
`GH200_NORMED`): the rows widened, times each row's fp32 inverse root, times the norm's weight (bf16 widened,
or fp32), rounded to bf16 once. A prologue stating another program (a shift, a row's scale beside a depth's
bias) is no formed cell (row 15869)."""

NORMED = ((Timed(frozenset(NORMED_08B), 12288, 12288, prologues=NORM_APPLIES), NORMED_08B_TIMED, ('sm80',)),)
"""The normed projections' receipts the template won: what they timed, the receipt, the generations they ran
on, each a formed product's forward and kernel gradient the template's. The GH200's, re-timed at today's
cuBLAS, are `GH200_NORMED`'s."""

CONVERTED = Epilogue(lambda values, acc: acc.astype(jnp.bfloat16))
"""An epilogue a receipt timed (`Timed.epilogue`): the fp32 sums converted to bf16, that rounding its one
output."""

ADDED = Epilogue(lambda values, acc: (acc + values[0] + values[1]).astype(jnp.bfloat16), (SUMS,) * 2)
"""The other (`Timed.epilogue`): two fp32 residuals the product's own extents added to its sums in turn, then
the convert to bf16, its one output (Qwen3.5-4B's region as the program pass prices it in its fine-tune
step)."""

EPILOGUED = (Timed(frozenset({(768, 3072)}), 8192, 8192, stored='bfloat16', epilogue=CONVERTED),
             Timed(frozenset({(2560, 9728), (2560, 4096)}), 2048, 2048, stored='bfloat16',
                   epilogue=CONVERTED),
             Timed(frozenset({(1024, 2560)}), 2048, 2048, stored='bfloat16', epilogue=ADDED),
             Timed(frozenset({(1024, 4096), (1024, 2816), (1024, 2048)}), 4096, 4096, stored='bfloat16',
                   epilogue=CONVERTED))
"""The dense bf16 forwards a GH200's receipt timed with their elementwise consumers in the template's
epilogue (`EPILOGUED_TIMED`), each one product's one bf16 output, `[in, out]` over the tokens each step
held: DiT-B's MLP up at 32 images' 8,192 tokens, Qwen3.5-4B's MLP up, a 4,096-wide projection and a
1,024-wide projection into its residual (two adds) at a fine-tune's 2,048 tokens, and a dense and a hybrid
LM's projections out of 1,024 features at 4 x 1,024."""

EPILOGUED_TIMED = ("a GH200, CUPTI medians interleaved, check 1 on 8 seeds against float64 truth: the "
                   "product with its epilogue in the template's launch faster than XLA's dot and its "
                   "epilogue's fusion at each forward `EPILOGUED` names; the template with the epilogue "
                   "apart behind XLA's")

AL_EPILOGUED = ("a GH200, CUPTI medians: the product with its epilogue in the template's launch against "
                "XLA's dot with that epilogue fused into its GEMM fusion, over the faster of XLA's arm and "
                "its A/A; check 1 on 8 seeds against float64 truth at the cells selected for the accuracy "
                "check")

EPILOGUED_GH200 = (
    (12288, CONVERTED, (2560, 64), 0.759), (12288, CONVERTED, (2560, 8192), 0.979),
    (12288, CONVERTED, (2560, 9216), 0.909), (12288, CONVERTED, (64, 2560), 0.913),
    (24576, CONVERTED, (2560, 4096), 0.951), (24576, CONVERTED, (2560, 8192), 0.874),
    (24576, CONVERTED, (2560, 9216), 0.895), (24576, CONVERTED, (4096, 2560), 0.972),
    (49152, CONVERTED, (2560, 1024), 0.964), (49152, CONVERTED, (2560, 4096), 0.938),
    (49152, CONVERTED, (2560, 8192), 0.879), (49152, CONVERTED, (2560, 9216), 0.848),
    (24576, CONVERTED, (2560, 64), 1.033), (49152, CONVERTED, (2560, 64), 1.056),
    (12288, ADDED, (1024, 2560), 1.158), (24576, ADDED, (1024, 2560), 1.249),
    (49152, ADDED, (1024, 2560), 1.263),
)
"""Qwen3.5-4B's epilogued projection forwards a GH200's receipt timed (`AL_EPILOGUED`):
each its tokens, its epilogue (`CONVERTED`, `ADDED`), its matrix `[in, out]` and the template's median over
the faster of XLA's two arms, its winner the template's at or under 1 (each passed check 1) and XLA's above. A
product the template ran faster than XLA by less than 5% there took no check 1 and holds no cell of its own:
its bare product's route, as every product's whose epilogue no receipt timed (the receipt's 12288 x 2560 ->
1024 and -> 4096, its 64-, 4096-, 8192- and 9216-deep forwards into 2560 at each count but those listed, its
24576 x 2560 -> 1024)."""

GELU_TANH = Epilogue(lambda values, acc: jax.nn.gelu(acc, approximate=True).astype(jnp.bfloat16))
"""GELU's tanh form then the convert to bf16 (`jax.nn.gelu(approximate=True)`): the cube, its scale and the
sum, tanh, one and the half, its product with the sums, the convert, its one output; the cube's exponent its
parameter, so a fifth power is another program."""

RELU_SQUARED = Epilogue(lambda values, acc: jnp.square(jnp.maximum(acc, 0.0)).astype(jnp.bfloat16))
"""ReLU squared then the convert to bf16: the sums' maximum with zero, its square, the convert, its one
output."""


def _logistic(values, acc: jax.Array) -> jax.Array:
    """Dew's logistic of the sums then the convert to bf16 (`precision.logistic_value`: `1 / (1 + e^-x)` in
    at least fp32, its exp accurate and its division true), its one output: the arithmetic of Dew's sigmoid
    gates (`activations.logistic`)."""
    from dew.nn.precision import logistic_value

    return logistic_value(acc).astype(jnp.bfloat16)


LOGISTIC = Epilogue(_logistic)
"""Dew's logistic before the convert (`_logistic`)."""

FORMS_EVIDENCE = ("GH200 receipts timing the template with its epilogue fused faster than XLA's default dot "
                  "and its epilogue's fusion at the cell's rows, check 1 passing on 8 seeds")
EPILOGUED_FORMS_GH200 = tuple((rows, form, (2560, 9216)) for form in (GELU_TANH, RELU_SQUARED, LOGISTIC)
                              for rows in (12288, 24576, 49152))
"""Qwen3.5-4B's MLP up with GELU's tanh form, ReLU squared or Dew's logistic before its convert, the template
with the epilogue fused faster than XLA's default at each count timed (`FORMS_EVIDENCE`, row 15741): each its
tokens, its epilogue and its matrix `[in, out]`, the template's cell. SiLU alone so timed ran behind XLA's and
holds none: its product's route."""

Cell = tuple[str, Made, bool, bool, bool]
"""A receipt's cells' generation, what they make, and whether a prologue forms their rows and an epilogue
writes their output (`MEASURED`)."""


def timings() -> tuple[Timing, ...]:
    """Every product a receipt timed (`Timing`): the 4B's (`FOUR_B_CELLS`), a TPU v5e's (`V5E_TIMED`), the
    normed projections' (`NORMED`, `GH200_NORMED`), the epilogued ones' (`EPILOGUED`, `EPILOGUED_GH200`,
    `EPILOGUED_FORMS_GH200`), the A100's grouped forwards' (`CUTLASS_A100_TIMED`) and each scoreboard's
    (`SCOREBOARDS`), the one source `MEASURED` and `grouped_matmul.DECLARED` both read."""
    return (*(Timing(generation, made, matrix, FOUR_B_TIMED._replace(stored=STORED[made]), winner, evidence)
              for (generation, made, matrix), (winner, evidence) in FOUR_B_CELLS.items()),
            *(Timing('sm90', made, matrix, Timed(frozenset({matrix}), rows, rows, stored=STORED[made]),
                     TEMPLATE if ratio <= generation.PARITY else REFERENCE,
                     f"{GH200_EVIDENCE}: the template {ratio:.3f}x XLA's dot", reference=GH200_BUILD,
                     ratio=ratio)
              for made, matrices in GH200_DENSE.items() for matrix, timed in matrices.items()
              for rows, ratio in timed.items()),
            *(Timing('v5e', made, matrix, Timed(frozenset(ratios), 8192, 8192, stored=STORED[made]),
                     TEMPLATE if ratio <= 1 else REFERENCE,
                     f"{V5E_TIMED_BY}: the template {ratio:.3f}x XLA's dot", ratio=ratio)
              for made, ratios in V5E_TIMED.items() for matrix, ratio in ratios.items()),
            *(Timing(generation, made, matrix, timed, TEMPLATE, evidence, formed=True)
              for timed, evidence, generations in NORMED for generation in generations
              for made in (Made.FORWARD, Made.KERNEL_GRADIENT) for matrix in sorted(timed.matrices)),
            *(Timing('sm90', made, matrix, timed, REFERENCE, GH200_EVIDENCE, formed=True,
                     reference=GH200_BUILD)
              for timed in GH200_NORMED for made in (Made.FORWARD, Made.KERNEL_GRADIENT)
              for matrix in sorted(timed.matrices)),
            *(Timing('sm90', Made.FORWARD, matrix, timed, TEMPLATE, EPILOGUED_TIMED, epilogued=True)
              for timed in EPILOGUED for matrix in sorted(timed.matrices)),
            *(Timing('sm90', Made.FORWARD, matrix,
                     Timed(frozenset({matrix}), rows, rows, stored='bfloat16', epilogue=epilogue),
                     TEMPLATE if ratio <= 1 else REFERENCE,
                     f"{AL_EPILOGUED}: the template {ratio:.3f}x XLA's", epilogued=True, ratio=ratio)
              for rows, epilogue, matrix, ratio in EPILOGUED_GH200),
            *(Timing('sm90', Made.FORWARD, matrix,
                     Timed(frozenset({matrix}), rows, rows, stored='bfloat16', epilogue=epilogue), TEMPLATE,
                     FORMS_EVIDENCE, epilogued=True)
              for rows, epilogue, matrix in EPILOGUED_FORMS_GH200),
            *(Timing('sm80', Made.FORWARD, matrix,
                     Timed(frozenset({matrix}), rows, rows, stored='bfloat16'),
                     TEMPLATE if ratio <= generation.PARITY else REFERENCE,
                     f"{CUTLASS_A100}: the template {ratio:.3f}x CUTLASS's", ratio=ratio, dense=False)
              for matrix, (rows, ratio) in CUTLASS_A100_TIMED.items()),
            *(timing for board in SCOREBOARDS for timing in board.timings()))


def timed_ratio(generation_name: str, made: Made, matrix: tuple[int, int], rows: int, *, dtype: str,
                stored: str) -> tuple[int, float] | None:
    """The rows a receipt timed `matrix` making `made` at on `generation_name`, nearest `rows` (the fewer of
    two as near), and the template's median over XLA's dot it states there: a bare product's (no prologue
    forming its rows, no epilogue writing its output) of `dtype` operands stored in `stored`, as the
    selector's cells key them (`Timed.dtype`, `Timed.stored`). What a region's price estimates of the
    template's product beside XLA's where XLA's holds its cell (`dew.algebra.fusion`), none of its own cell's
    measurement; None where no receipt states one."""
    timed = _ratios().get((generation_name, made, matrix, dtype, stored))
    if not timed:
        return None
    return min(timed, key=lambda each: (abs(each[0] - rows), each[0]))


@functools.cache
def _ratios() -> dict[tuple[str, Made, tuple[int, int], str, str | None], tuple[tuple[int, float], ...]]:
    """Each bare dense product's stated ratios (`Timing.ratio`) by generation, what it makes, its matrix and
    the dtypes it was timed at: each timed rows' ratio (`timed_ratio`'s table, read once)."""
    found: dict[tuple[str, Made, tuple[int, int], str, str | None], list[tuple[int, float]]] = {}
    for timing in timings():
        if timing.ratio is not None and timing.dense and not (timing.formed or timing.epilogued):
            key = (timing.generation, timing.made, timing.matrix, timing.timed.dtype, timing.timed.stored)
            found.setdefault(key, []).append((timing.timed.fewest, timing.ratio))
    return {key: tuple(sorted(each)) for key, each in found.items()}


def _measured() -> dict[Cell, tuple[Timed, ...]]:
    """Each receipt's scope by its cells' generation, what they make, whether they are dense, and whether a
    prologue forms their rows and an epilogue writes their output (`MEASURED`), from `timings`."""
    measured: dict[Cell, tuple[Timed, ...]] = {}
    for timing in timings():
        key = (timing.generation, timing.made, timing.dense, timing.formed, timing.epilogued)
        measured[key] = (*measured.get(key, ()), timing.timed)
    return measured


QKV_CHAINED_TIMED = ("a GH200, CUPTI medians: the query, key and value's bf16 input gradient chained in one "
                     "launch faster than XLA's (cuBLAS's) three products at Llama-3.1-8B's 4 x 3072 rows and "
                     "at Qwen3.5-4B's, and at the 8B's than the template's three products each added in the "
                     "next's epilogue; behind XLA's at the 4B's 1 x 2048, provisional")

class Together(NamedTuple):
    """A receipt of products in one launch (`Kind.together`) and the kernel it timed winning: on what
    generation and what they make (`made`), the geometries, rows and arithmetic it timed (`timed`), the kernel
    (`winner`, a grouped selector's kernel by name) and the receipt (`evidence`): the one record a call's cell
    (`grouped_matmul.grouped_case`) and its declared route (`grouped_matmul.DECLARED`) both read, and the
    build its reference ran (`reference`; None where it recorded none)."""

    generation: str
    made: Made
    timed: Timed
    winner: str
    evidence: str
    reference: Reference | None = None


QKV_4B_SHORT = (('chained', 2560, (1024, 1024, 8192)),)
"""Qwen3.5-4B's query, key and value chained input gradient, where its receipt measured the template behind
XLA at 1 x 2048 (rows 9665, 9768, 10151)."""

TOGETHER = (
    Together('sm90', Made.INPUT_GRADIENT, Timed(frozenset(QKV_4B_SHORT), 2048, 2048), 'apart',
             QKV_CHAINED_TIMED),
)
"""The products in one launch receipts timed losing to running apart (`Together`): declared to `'apart'`
(`grouped_matmul.DECLARED`); every other products-in-one-launch call defaults to the template
(kernel-templates.md §7; rows 9665, 9768)."""


FOUR_B_GH200 = "a GH200, CUPTI medians, cuBLASLt autotuned at run, 24,576 tokens"
FOUR_B_GH200_PAIRED = ("a GH200 under its power cap, the kernel gradient on a multicast pair, CUPTI medians "
                       "interleaved with cuBLASLt's, autotuned in the same process, 24,576 tokens")
FOUR_B_B200 = "a B200, CUPTI medians, cuBLASLt autotuned at run, 24,576 tokens"
B200_GRID = ("the B200 grid, same-round ratios, cuBLASLt autotuned at run, 24,576 tokens; its down kernel "
             "gradient the template's")

FOUR_B_CELLS: dict[tuple[str, Made, tuple[int, int]], tuple[str, str]] = {
    ('sm90', Made.FORWARD, (9216, 2560)): (REFERENCE, f"{FOUR_B_GH200}: the template 1.01x XLA's dot"),
    ('sm90', Made.FORWARD, (2560, 1024)): (TEMPLATE, f"{FOUR_B_GH200}: the template 0.96x XLA's dot"),
    ('sm90', Made.FORWARD, (2560, 64)): (REFERENCE, f"{FOUR_B_GH200}: the template 1.294x XLA's dot"),
    ('sm90', Made.INPUT_GRADIENT, (2560, 1024)): (TEMPLATE, f"{FOUR_B_GH200}: the template 0.949x XLA's dot"),
    ('sm90', Made.INPUT_GRADIENT, (2560, 64)): (TEMPLATE, f"{FOUR_B_GH200}: the template 0.93x XLA's dot"),
    ('sm90', Made.KERNEL_GRADIENT, (2560, 1024)): (
        TEMPLATE, f"{FOUR_B_GH200_PAIRED}: the template 0.784x XLA's dot"),
    ('sm90', Made.KERNEL_GRADIENT, (2560, 64)): (
        TEMPLATE, f"{FOUR_B_GH200_PAIRED}: the template 0.39x XLA's dot"),
    ('sm100', Made.FORWARD, (2560, 64)): (
        REFERENCE, f"{B200_GRID}: the template 1.216x XLA's dot (1.225x alone)"),
    ('sm100', Made.INPUT_GRADIENT, (2560, 9216)): (
        REFERENCE, f"{FOUR_B_B200}: the template 1.009x XLA's dot"),
    ('sm100', Made.KERNEL_GRADIENT, (2560, 9216)): (
        REFERENCE, f"{B200_GRID}: the template 1.355x XLA's dot (1.303x alone)"),
    ('sm100', Made.KERNEL_GRADIENT, (2560, 1024)): (
        REFERENCE, f"{B200_GRID}: the template 1.148x XLA's dot (1.326x alone)"),
}
"""The 4B's projections (`FOUR_B`) at 24,576 tokens: (generation, what the product makes, its
matrix) to its winner's route and the receipt, each a cell where its winner is not its kind's route
(`grouped_matmul.DECLARED`). The GH200's up and down at 24,576, re-timed at today's cuBLAS, are
`GH200_DENSE`'s; its others here were timed at an older build (`stale`)."""

GH200_BUILD = Reference("0.12.2.post9", 120902)
"""The build `GH200_DENSE`'s receipts ran: jaxlib 0.12.2.post9, its CUDA plugin's cuBLAS 12.9.2."""
GH200_EVIDENCE = ("GH200 receipts timing the template against XLA's dot at `GH200_BUILD`, its cuBLAS "
                  "autotuned in the same session, at the cell's rows")
GH200_NORMED = (Timed(frozenset(NORMED_08B), 12288, 12288, prologues=NORM_APPLIES),
                Timed(frozenset(NORMED_4B_8B), 4096, 4096, prologues=NORM_APPLIES),
                Timed(frozenset(NORMED_4B_8B), 12288, 12288, prologues=NORM_APPLIES))
"""The GH200's normed projections re-timed at `GH200_BUILD` (`GH200_EVIDENCE`), each at the rows timed alone
(an older build gave the template these cells): the norm in the template's prologue ran behind the norm then
XLA's dot at every one, each a formed product's forward and kernel gradient XLA's, the norm apart, until the
template's walk wins them back (row 15790)."""
GH200_DENSE: dict[Made, dict[tuple[int, int], dict[int, float]]] = {
    Made.FORWARD: {
        (2560, 9216): {4096: 1.034, 8192: 1.057, 12288: 1.024, 24576: 1.076},
        (9216, 2560): {8192: 1.011, 12288: 1.105}, (2560, 8192): {12288: 1.053},
        (2560, 4096): {12288: 1.047}, (4096, 2560): {12288: 1.084}, (2560, 10240): {12288: 1.064},
        (2560, 1024): {8192: 0.997}, (4096, 6144): {8192: 1.034}, (4096, 4096): {8192: 1.019},
        (4096, 28672): {8192: 1.099}, (14336, 4096): {8192: 1.001}, (4096, 24576): {8192: 1.027},
        (12288, 4096): {8192: 1.010}, (5120, 10240): {8192: 1.048}, (5120, 51200): {8192: 1.000},
        (25600, 5120): {8192: 0.998}, (28672, 8192): {8192: 1.015},
    },
    Made.INPUT_GRADIENT: {
        (2560, 9216): {4096: 1.166, 8192: 1.014, 12288: 1.026, 24576: 1.014},
        (9216, 2560): {4096: 1.067, 8192: 1.049, 12288: 1.043, 24576: 1.071},
        (2560, 8192): {4096: 1.163, 12288: 1.047, 24576: 1.021},
        (2560, 4096): {4096: 1.208, 12288: 1.070, 24576: 1.033},
        (4096, 2560): {4096: 1.042, 12288: 1.047, 24576: 1.048}, (2560, 10240): {12288: 1.079},
        (2560, 1024): {8192: 1.122, 12288: 1.048}, (4096, 6144): {8192: 1.008}, (4096, 4096): {8192: 1.024},
        (4096, 28672): {8192: 1.048}, (14336, 4096): {8192: 1.052}, (4096, 24576): {8192: 1.006},
        (12288, 4096): {8192: 1.056}, (5120, 10240): {8192: 1.012}, (5120, 51200): {8192: 1.012},
        (25600, 5120): {8192: 1.031}, (28672, 8192): {8192: 1.007},
    },
    Made.KERNEL_GRADIENT: {
        (2560, 9216): {4096: 1.127, 8192: 1.045, 12288: 1.091, 24576: 1.090},
        (9216, 2560): {4096: 1.124, 8192: 1.102, 12288: 1.159, 24576: 1.116}, (2560, 8192): {12288: 1.020},
        (2560, 4096): {12288: 1.063}, (4096, 2560): {12288: 1.084}, (2560, 10240): {12288: 1.163},
        (2560, 1024): {8192: 1.333, 12288: 1.230}, (4096, 6144): {8192: 1.003}, (4096, 4096): {8192: 1.016},
        (4096, 28672): {8192: 1.089}, (14336, 4096): {8192: 1.050}, (4096, 24576): {8192: 1.053},
        (12288, 4096): {8192: 1.046}, (5120, 10240): {8192: 1.045}, (5120, 51200): {8192: 0.989},
        (25600, 5120): {8192: 1.057}, (28672, 8192): {8192: 1.007},
    },
}
"""The GH200's dense products re-timed at `GH200_BUILD` (`GH200_EVIDENCE`): by what the product makes and its
matrix `[in, out]`, each timed rows' template median over XLA's dot (its newest receipt of the derived route),
each a cell of those rows: the template's where at parity (within `generation.PARITY`: kernel-templates.md §1,
a template replacing its reference at parity), XLA's dot past it, its walk behind cuBLAS's there (row 15790)
until it wins them back (§7). Its kinds' routes are `GH200_KINDS`'."""

GH200_KINDS: dict[Made, str] = dict.fromkeys(
    (Made.FORWARD, Made.INPUT_GRADIENT, Made.KERNEL_GRADIENT),
    f"{GH200_EVIDENCE}: the template behind XLA's dot past parity at some re-timed product of each kind")
"""The GH200's dense kinds XLA's dot takes whole, each with why (`grouped_matmul._declared`): its
forwards, input and kernel gradients (an exact kernel gradient's sums keyed apart), the template behind past
parity at some product `GH200_DENSE` re-timed of each, its products at parity their own cells. A projection
none of whose products launches the template takes the binder's launch arm (`derivatives.bind`'s),
whose reverse holds only the parameters back until its cotangent arrives (row 15799), so a step of them
holds no more than gemm's own reverse."""


MEASURED = _measured()
"""The products each generation's receipts timed (`timings`), by what the product makes, whether it is dense
and whether a prologue forms its rows: one of them is a cell of its own (`Kind.matrix` over `Kind.span`) where
its winner is not its kind's route (`grouped_matmul.DECLARED`), its kind's otherwise
(`grouped_matmul.GroupedCase.cell`); every other product its kind's."""


def stale(build: Reference) -> tuple[Timing | Together, ...]:
    """Each GPU receipt whose reference ran another build than `build` (`installed`), or recorded none: the
    cells to re-time before a release on `build` publishes. Flagged, not dropped: each keeps routing as it
    does until a re-timed receipt replaces it, as `grouped_matmul._declared` derives its kinds' routes from
    these receipts and a kind left unmeasured would take the template whole."""
    return tuple(receipt for receipt in (*timings(), *TOGETHER)
                 if receipt.generation.startswith("sm") and receipt.reference != build)


def unstamped() -> tuple[tuple[str, str, str], ...]:
    """The GPU cells the other GEMM products' receipts declare, none stamped with the build it ran, so stale
    at every build as `stale`'s unrecorded ones are: each `(generation, product, cell)`, an NVFP4 product's
    (`NVFP4_CELLS`), a blockwise FP8 one's (`BLOCKWISE_CELLS`), a block-scaled one's (`MX_CELLS`,
    `NVFP4_BLOCK_CELLS`) and a grouped forward on CUTLASS (`CUTLASS_FORWARD`)."""
    return (*((generation, "nvfp4", rows.value) for generation, rows in NVFP4_CELLS),
            *((generation, "blockwise fp8", repr(product)) for generation, product in BLOCKWISE_CELLS),
            *((generation, name, repr(product)) for name, cells in (("mxfp8", MX_CELLS),
                                                                    ("nvfp4 block", NVFP4_BLOCK_CELLS))
              for generation, product in cells),
            *((generation, "grouped forward", "on CUTLASS") for generation in CUTLASS_FORWARD))


class PackedRows(enum.Enum):
    """An NVFP4 call's size as its receipts measure it (`gemm.PackedCase.cell`): decode-sized (at most
    `NVFP4_DECODE_ROWS` rows, the packed matrix's bytes its time) or a prefill."""

    DECODE = 'decode'
    PREFILL = 'prefill'


NVFP4_DECODE_ROWS = 64
"""The most rows a decode-sized NVFP4 call has (`gemm.PackedCase.cell`): the receipts' largest decode row
count."""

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


class Blockwise(NamedTuple):
    """A blockwise-scaled FP8 product as a receipt timed it (`BLOCKWISE_CELLS`, `gemm.ScaledCase`): its
    `rows`, the `depth` its blocks' steps walk, its `width`, its `groups`' matrices and the columns a column
    scale covers (`per`: a weight block's 128, or one), its launch's one for every output dtype (it stores
    fp32, which XLA rounds after it)."""

    rows: int
    depth: int
    width: int
    groups: int
    per: int

    @classmethod
    def of(cls, lhs, kernel, group_sizes, row_scales, column_scales, per: int) -> 'Blockwise | None':
        """The product of these operands (`kernel` K-major, `[groups, width, depth]`, a column scale every
        `per` columns) where the receipts' operands are theirs: E4M3 codes and fp32 scales, every one read
        whole on every device as its launch reads it (`templates.gemm.launched_whole`); None for any other
        (E5M2 codes, 16-bit scales, operands a mesh axis splits: a launch no receipt timed, or one that
        cannot take them)."""
        from dew.nn.kernels.templates.gemm import launched_whole

        codes = lhs.dtype == kernel.dtype == jnp.float8_e4m3fn
        scales = row_scales.dtype == column_scales.dtype == jnp.float32
        if not (codes and scales and launched_whole(lhs, kernel, group_sizes, row_scales, column_scales)):
            return None
        return cls(lhs.shape[0], lhs.shape[1], kernel.shape[1], kernel.shape[0], per)


BLOCKWISE_GH200 = ("a GH200, CUPTI medians, check 1 green against an independent float64 and per-block FP8 "
                   "cuBLASLt in every cell, its native scale-edge cells passed: the template far ahead of "
                   "XLA's arm of the same arithmetic (xla_products.step_scaled), bfloat16 and float32 out "
                   "alike")
"""The receipt behind the blockwise FP8 product's cells (`BLOCKWISE_CELLS`, row 4518)."""

ROUTED_GATE = Blockwise(8192, 7168, 2048, 256, 128)
"""DeepSeek-V3's routed gate and up at 8192 rows over its 256 experts, a weight block's column scales."""
ROUTED_DOWN = Blockwise(8192, 2048, 7168, 256, 128)
"""DeepSeek-V3's routed down at 8192 rows (the gate's input gradient's launch extents)."""

BLOCKWISE_CELLS: dict[tuple[str, Blockwise], str] = {
    ('sm90', ROUTED_GATE): f"{BLOCKWISE_GH200}: DeepSeek-V3's routed gate and up, 0.030x XLA's",
    ('sm90', Blockwise(32768, 7168, 2048, 256, 128)):
        f"{BLOCKWISE_GH200}: DeepSeek-V3's routed gate and up, 0.020x XLA's",
    ('sm90', ROUTED_DOWN): f"{BLOCKWISE_GH200}: DeepSeek-V3's routed down, 0.034x XLA's",
    ('sm90', Blockwise(32768, 2048, 7168, 256, 128)):
        f"{BLOCKWISE_GH200}: DeepSeek-V3's routed down, 0.024x XLA's",
    ('sm90', Blockwise(8192, 2048, 768, 128, 128)):
        f"{BLOCKWISE_GH200}: Qwen3-30B-A3B's routed gate, 0.037x XLA's",
}
"""The blockwise FP8 products a receipt timed on a GH200, each its rows and matrices exactly (a product of
others takes XLA's arm: kernel-templates.md §1, a cell over its timed rows), to the receipt by which the
template's walk runs them (`gemm.BLOCKWISE_FP8`): the product's launch, whichever call makes it. The kernel
gradient's walk (`gemm.blockwise_fp8_kernel_gradient`) and an epilogue's several outputs are other
launches, untimed."""


class BlockScaled(NamedTuple):
    """A block-scaled product as a receipt times it (`MX_CELLS`, `NVFP4_BLOCK_CELLS`, `gemm.ScaledCase`): the
    `rows` its launch walks (each group's whole 128-row blocks, or a gather's), the `depth` its scales block,
    its `width` and its `groups`' matrices, whether its rows are a table's gather, whether its launch walks
    one group's rows with no row table (`dense`), and the epilogue that finishes its outputs as its program
    states it with their dtypes and forms (`gemm.block_scaled_cell`; None for none): each another launch,
    timed apart."""

    rows: int
    depth: int
    width: int
    groups: int
    gathered: bool = False
    dense: bool = False
    epilogue: tuple | None = None


MX_CELLS: dict[tuple[str, BlockScaled], str] = {}
"""The MXFP8 products (`gemm.mxfp8_product`) a receipt timed Blackwell's block-scaled template faster than
the decoded operands' product in XLA, each its rows and matrices exactly, to that receipt (`gemm.MXFP8`): none
yet (row 4519), so the template runs only where named."""

NVFP4_BLOCK_CELLS: dict[tuple[str, BlockScaled], str] = {}
"""`MX_CELLS`' NVFP4 products (`gemm.nvfp4_block_product`, `gemm.NVFP4_BLOCK_OP`): none yet (row 4519)."""
