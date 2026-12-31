"""The grouped GEMM's epilogue stage: its selector (`EPILOGUE`), which runs a projection's stated consumer in
the launch's epilogue (`projections.planned_squares`) or after the product in XLA, the form a summing
consumer stores its row sums in (`SUMMED`), and the price of a product with its consumers in its epilogue
against the product and the consumers apart (`priced`), which a paired gated MLP weighs
(`gated_mlp`)."""

import collections
import dataclasses
import functools
from collections.abc import Callable, Hashable

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.extend import core as jax_core

from dew import _cache
from dew._facts import Held
from dew._rime import facts as cost, op_work, pricing
from dew.nn.kernels import generation, grouped_matmul, targets
from dew.nn.kernels._gemm import quantized
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.hooks import NO_HOOK, Hook
from dew.nn.kernels.selection import Kernel, Op, Refusal, Requirement, analysed, decided


@dataclasses.dataclass(frozen=True)
class Region:
    """A product and its consumers as `priced` reads them: the product's extents (rows, depth, width), its
    operands' and its result's dtypes, the precision it declares (which its passes are priced at: a float32
    product at HIGHEST takes TF32's three), its operands' bytes as stored (a grouped product's every bank of
    its matrix), the consumers' program on the whole product, and the bytes of the arrays they capture and of
    their outputs."""

    rows: int
    depth: int
    width: int
    operands: jnp.dtype
    result: jnp.dtype
    precision: jax.lax.PrecisionLike
    operand_bytes: float
    consumers: jax_core.Jaxpr
    captured_bytes: float
    output_bytes: float


def priced(region: Region, target: targets.GpuTarget) -> tuple[float | None, float | None, bool]:
    """`region`'s seconds on `target`, fused and unfused, from one model: fused, the launch's seconds as a
    step's launch is priced (`cost.seconds`: its units overlapped at the whole device's rates, its products in
    their tensor mode, its operands, captured arrays and outputs in device memory, or its in-kernel span where
    longer, and its fixed launch, `GpuTarget.launch_seconds`), its consumers' work in it; unfused, the plain
    launch writing the product at its result dtype, then XLA's fusion of the consumers reading it
    (`dew._rime.facts.Fused`), their program priced by the algebra's one path (`dew._rime.pricing.priced`).
    Beside them, whether fused is the cheaper: fewer seconds, and no more work no rule prices
    (`cost.Work.unpriced_operations`: a special function a launch compiles in a form no count prices, an
    accurate sine, is no free work). Work at a rate the target leaves unread is the arms' alike, which bars
    no fusion. None where the target states no tensor rate."""
    if cost.rates(target, device=True).tensor is None:
        return None, None, False
    product = op_work.product_work(region.rows, region.depth, region.width, dtype=region.operands,
                                   precision=region.precision, on=target)
    written = region.rows * region.width * jnp.dtype(region.result).itemsize
    # The enclosing launch accounts for traffic and launch count. Only the consumers' operations execute
    # inside it, priced as their standalone program is.
    consumers = pricing.priced(region.consumers, target).work.replace(device_bytes=0, device_reads=(),
                                                                       kernels=0)
    fused = product + consumers + cost.Work(
        device_bytes=region.operand_bytes + region.captured_bytes + region.output_bytes)
    plain = product + cost.Work(device_bytes=region.operand_bytes + written)
    apart = consumers + cost.Work(device_bytes=written + region.captured_bytes + region.output_bytes,
                                  kernels=1.0)
    # A pass reading a materialized array depends on at least one device load. Its bandwidth alone can quote
    # less than the latency of one copy on a short grid.
    floor = 0.0 if target.copy_latency is None else target.copy_latency[0]
    fused_seconds = cost.seconds(fused, target)
    unfused_seconds = cost.seconds(plain, target) + max(cost.Fused(target)(apart), floor)
    no_more = fused.unpriced_operations <= (plain + apart).unpriced_operations
    return fused_seconds, unfused_seconds, fused_seconds < unfused_seconds and no_more


SUMMED = quantized.Form(targets.Multiprocessor().warp_threads, transposed=True, summed=True)
"""A summing consumer's form: one partial per warp, each lane contributing one fp32 value."""


@dataclasses.dataclass(frozen=True, eq=False)
class StoredLaunch:
    """A projection's launch storing its consumer as `EPILOGUE`'s requirements of it read it, each fact asked
    as a requirement reaches it: the output's `columns` and the rows' `dtype`; the refusals the norm's
    selection gives the supplied total (`consumer`, None where its launch reads it) and the products' gives
    the launch (`launch`, None where Rime's GEMM takes it), another op's named kernel refused among them,
    returned and never raised; and whether the plain projection is Rime's launch too (`plain_on_rime`),
    which weighs the two alike."""

    columns: int
    dtype: jnp.dtype
    consumer: Callable[[], Refusal | None]
    launch: Callable[[], Refusal | None]
    plain_on_rime: Callable[[], bool]


@dataclasses.dataclass(frozen=True, eq=False)
class StoredConsumer:
    """A projection's consumer stored in its launch (`projections.planned_squares`: its rows' sums of squares,
    for the RMS norm after it) as `EPILOGUE`'s kernels read it, each fact apart, so a call naming the stage
    fused reads every one that refuses it (`selection.KernelRefused.refusals`): whether the norm reads the
    projection's own rows, none changed between them (`direct`), and takes their sum of squares in place of
    them (`summed`); whether a caller reads either's original arrays (`observed`); what of the projection's
    own `form` the stage cannot take (a quantization recipe or a recipe's chain, rows no device holds whole, a
    bias no epilogue takes, one GEMM standing in for no projection's own call); and the launch it plans
    (`planned`), None where one of those already refuses it."""

    direct: bool = True
    summed: bool = True
    observed: bool = False
    form: Refusal | None = None
    planned: StoredLaunch | None = None


def _of_launch(requirement: Requirement[StoredLaunch]) -> Requirement[StoredConsumer]:
    """`requirement` of a consumer's planned launch (`StoredConsumer.planned`), which one planning none
    meets."""
    return analysed(requirement.code,
                    lambda case: None if case.planned is None else requirement.analysis(case.planned),
                    requirement.row, requirement.kind)


LAUNCH_SUPPORTS: tuple[Requirement[StoredLaunch], ...] = (
    Requirement('columns', lambda launch: launch.columns % SUMMED.divisor == 0,
                lambda launch: f"{launch.columns} columns are no whole {SUMMED.divisor}-column blocks of the "
                               "summed output", INHERENT),
    Requirement('dtype', lambda launch: launch.dtype.itemsize <= 2,
                lambda launch: f"{launch.dtype} rows are wider than the summed epilogue's 16-bit products",
                INHERENT),
    analysed('consumer', lambda launch: launch.consumer(), INHERENT),
    # A product named portable plans no launch (`stage`); what the output and the norm refuse, they do still.
    analysed('launch', lambda launch: None if grouped_matmul.names_portable() else launch.launch(), INHERENT),
    Requirement('comparable', lambda launch: launch.plain_on_rime(),
                "the plain projection runs another launch, so storing the consumer is not weighed alike",
                INHERENT, kind='measured'),
)
"""What the stored stage needs of the launch a projection plans (`StoredLaunch`)."""

EPILOGUE: Op[StoredConsumer] = Op(Choice.GEMM_EPILOGUE, (
    Kernel('fused', (
        analysed('stage', lambda _: (grouped_matmul.PORTABLE_STAGE if grouped_matmul.names_portable()
                                     else None), INHERENT),
        Requirement('producer', lambda case: case.direct,
                    "the norm after the sublayer reads no projection's own rows", INHERENT),
        Requirement('consumer', lambda case: case.summed,
                    "the norm after the projection takes no sum of squares in place of its rows", INHERENT),
        Requirement('observed', lambda case: not case.observed,
                    "a captured or intercepted projection or norm reads its original arrays", INHERENT),
        analysed('projection', lambda case: case.form, INHERENT),
        *map(_of_launch, LAUNCH_SUPPORTS)), rime=True),
    Kernel('xla', (), generic=True, portable=True)),
    named_from={(Choice.GROUPED_MATMUL, 'xla'): 'xla'})
"""The epilogue's selector: a projection's stated consumer in the launch's epilogue, else after the product
in XLA, where a product named portable takes it. The kernel is Rime's grouped GEMM (`grouped_matmul.RIME`),
the one whose hooks a stage runs in, wherever Rime's plugin or XLA compiles the program; one named takes every
call or refuses it (`selection.KernelRefused`), never falls back."""

_SQUARES: collections.OrderedDict[Hashable, Held[generation.Route]] = collections.OrderedDict()


def squared_product(rows, matrix, name, norm, *, precision, interpret_on_cpu=False,
                    prologue=NO_HOOK, epilogue=NO_HOOK, applied=None, applied_name=None):
    """The checkpointed rows and their sum of squares where that store wins.
    Else None leaves the caller its ordinary product and norm."""
    store = planned_squares(rows, matrix, name, norm, precision=precision, interpret_on_cpu=interpret_on_cpu,
                            prologue=prologue, epilogue=epilogue, applied=applied, applied_name=applied_name)
    return None if store is None else store(rows, matrix, epilogue.sides)


def planned_squares(rows, matrix, name, norm, *, precision, interpret_on_cpu=False,
                    prologue=NO_HOOK, epilogue=NO_HOOK, applied=None, applied_name=None):
    """Price the local shapes first. The winning store takes the rows, matrix and actual epilogue sides."""
    from dew.nn.kernels import gemm as gemm_mod, gemm_route, norm_swiglu
    from dew.nn.kernels._gemm.hooks import StatedEpilogue
    from dew.nn.kernels.options import DECISIONS_HELD, choice_context
    from dew.nn.norms import Squared

    dtype, finish = jnp.dtype(rows.dtype), epilogue.fn

    def squared(acc, *sides):
        value = acc if finish is None else finish(acc, *sides)
        rounded = value.astype(dtype)
        return rounded, jnp.square(rounded.astype(jnp.float32))

    after = StatedEpilogue(squared, out_forms=(None, SUMMED))
    outputs = (dtype, jnp.dtype(jnp.float32))
    inputs, weight, original, before, held = jax.tree.map(
        lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype), (rows, matrix, epilogue, prologue, applied))
    key = inputs, weight, original, before, held, norm, precision, interpret_on_cpu, choice_context()

    def priced_route():
        # The complete rows of this device's projection, after its map has
        # gathered the weight. Its quoted norm reads these same rows.
        source = inputs.update(shape=(inputs.shape[0], weight.shape[-1]))

        def consumer() -> Refusal | None:
            # Only a supplied-total norm consumer uses the GEMM sum-of-squares epilogue.
            with generation.probing():
                return norm_swiglu.supplied_total_refused(
                    norm.norm.implementation, source, norm.scale, norm.norm.result_dtype(dtype),
                    fp32_statistics=True, dynamic_epsilon=norm.dynamic_epsilon)

        call = {"precision": precision, "interpret_on_cpu": interpret_on_cpu, "prologue": before,
                "applied": held}
        # Every reason the stage does not apply is its selector's (`EPILOGUE`): one a call names fused
        # raises there, never falling back to the ordinary projection.
        planned = StoredLaunch(
            weight.shape[-1], dtype, consumer,
            functools.partial(gemm_route.stored_launch, inputs, weight, original, after, outputs, **call),
            functools.partial(gemm_route.plain_on_rime, inputs, weight, original, **call))
        return decided(EPILOGUE, StoredConsumer(planned=planned))

    route = _cache.holding(_SQUARES, key, priced_route, DECISIONS_HELD)
    if route.kernel != 'fused':
        return None

    def store(rows, matrix, sides):
        # The stage this launch runs, reported at every launch storing squares (a held decision traces none).
        generation.published(route)
        out, partials = gemm_mod.gemm(
            rows, matrix, epilogue=Hook(after, sides), out_dtype=dtype,
            stages=(Choice.GEMM_EPILOGUE,), out_dtypes=outputs, summed_as=(dtype,),
            precision=precision, prologue=prologue, interpret_on_cpu=interpret_on_cpu,
            applied=applied, applied_name=applied_name)
        # The norm reads both leaves. Saving just one would replay the whole product.
        value = Squared(out, jax.lax.stop_gradient(partials).sum(axis=0)[:, None])
        return value if name is None else jax.tree.map(lambda leaf: checkpoint_name(leaf, name), value)

    return store
