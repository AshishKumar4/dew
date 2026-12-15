"""The price of a form (docs/design/algebra.md §6.5): each term's work in the one cost vocabulary
(`templates.cost.Work`, `work`), from its operands' shapes (`rules.shape`) and its parameters, turned into
seconds by a schedule over a GPU target's facts (`GpuTarget`, their one owner): XLA's fusion for
the compile-time pass over a program (`fused`), or a template's tile walk for a form a template's algebra
takes (`walk`). Each shared value is priced once over the extracted DAG (egglog's `DagCostModel`, extracted
exactly: `dew.algebra.extract`)."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
from egglog import BaseExpr, DagCostModel, EGraph, String, Vec

from dew.algebra import _bind
from dew.algebra.extract import Level
from dew.algebra.rules import BOUND_AS, CONTRACTED, dtype as dtype_fact, param_dtype, shape
from dew.algebra.terms import RESCALE, Region, Term, args_of, integer, integers, key, text
from dew.nn import programs
from dew.nn.kernels.targets import GpuTarget
from dew.nn.kernels.templates import cost as kernel_cost, operation_work
from dew.nn.kernels.templates.cost import Work
from dew.nn.kernels.templates.product_modes import product_mode


@functools.lru_cache
def pricing_key(facts: GpuTarget) -> GpuTarget:
    """A target's Algebra prices, not the allocation capacity used to fit a launch.

    Keep the rates, architecture and every other target field; only the memory budget is
    irrelevant to work, scheduling, and extraction. Do not change the assumed launch target.
    """
    return facts if facts.memory is None else dataclasses.replace(facts, memory=None)


def shape_of(graph: EGraph, term, held: dict | None = None) -> tuple[int, ...] | None:
    """The shape of the value `term`, an e-class the extractor supplied, stands for (`rules.shape`), kept in
    `held` (by `terms.key`) where given: an extraction asks each e-class's shape of every node reading it,
    and a lookup in the e-graph is egglog's own program, dear each (much of a gemma3n training step's
    pass)."""
    named = key(term)
    if held is not None and named in held:
        return held[named]
    known = graph.lookup_function_value(_bind.call(shape, term, of=Vec))
    found = None if known is None else integers(known)
    if held is not None:
        held[named] = found
    return found


def _dtype_fact(graph: EGraph, fact, target, tag: str, held: dict | None) -> np.dtype | None:
    """Look up a string-valued dtype fact in `graph`, cached in `held` under `tag`."""
    named = (tag, key(target))
    if held is not None and named in held:
        return held[named]
    known = graph.lookup_function_value(_bind.call(fact, target, of=String))
    found = None if known is None else jnp.dtype(text(known))
    if held is not None:
        held[named] = found
    return found


def dtype_of(graph: EGraph, term, held: dict | None = None) -> np.dtype | None:
    """The scalar dtype of `term`, an e-class the extractor supplied (`rules.dtype`), kept in `held` where
    given (row 12974)."""
    return _dtype_fact(graph, dtype_fact, term, "dtype", held)


def param_dtype_of(graph: EGraph, parameter, held: dict | None = None) -> np.dtype | None:
    """The stated result dtype of an equation's `parameter` (`rules.param_dtype`), kept in `held` where
    given."""
    return _dtype_fact(graph, param_dtype, parameter, "param_dtype", held)


def fact_holds(graph: EGraph, fact, operand, tag: str, held: dict) -> bool:
    """Whether table-backed `fact(operand)` holds in `graph`, cached in `held` under `tag`."""
    named = (tag, key(operand))
    if named not in held:
        held[named] = graph.lookup_function_value(_bind.call(fact, operand, of=BaseExpr)) is not None
    return held[named]


VALUE = jnp.dtype(jnp.float32)
"""The dtype a term's value is priced at where the e-graph holds none (a leaf's and a product's are their
own): a vector lane's fp32, as `LANE_BYTES` keeps it."""


def _shapes(graph: EGraph, operands, held: dict | None) -> list[tuple[int, ...]] | None:
    """The shapes of `operands`, e-classes the extractor supplied (`shape_of`, kept in `held`); None where one
    is unknown."""
    shapes = [shape_of(graph, operand, held) for operand in operands]
    known = [shape for shape in shapes if shape is not None]
    return known if len(known) == len(shapes) else None


def _operation_work(primitive, inputs, outputs, params, on: GpuTarget,
                    fp32: bool | None = None) -> Work:
    """`operation_work.operation_work`, the kernels' counter's one rule, on `on`."""
    return operation_work.operation_work(primitive, inputs, outputs, params, on, fp32=fp32)


def _priced(primitive, params, shapes: list[tuple[int, ...]], made: tuple[int, ...],
            on: GpuTarget, dtype=None, *,
            in_dtypes: list[np.dtype | None] | None = None) -> Work:
    """Price the traced widths, without borrowing the synthetic vector dtype as evidence of fp32 work."""
    out_dt = VALUE if dtype is None else dtype
    known = (None,) * len(shapes) if in_dtypes is None else in_dtypes
    inputs = [jax.ShapeDtypeStruct(s, out_dt if dt is None else dt)
              for s, dt in zip(shapes, known, strict=True)]
    return _operation_work(primitive, inputs, [jax.ShapeDtypeStruct(made, out_dt)], params, on,
                           fp32=dtype == VALUE)


def _elementwise(graph: EGraph, primitive, params, operands, held: dict | None,
                 on: GpuTarget, *, parameter=None, predicate: bool = False) -> Work:
    """Price the operands' dtype facts and the equation's stated result dtype. A borrowed e-graph cannot
    evaluate the output term in a cost callback, only its supplied operands and parameter index."""
    shapes = _shapes(graph, operands, held)
    if shapes is None:
        return Work()
    in_dtypes = [dtype_of(graph, operand, held) for operand in operands]
    stated = None if parameter is None else param_dtype_of(graph, parameter, held)
    if stated is not None:
        out_dt = stated
    elif predicate:
        out_dt = jnp.dtype(jnp.bool_)
    else:
        values = (in_dtypes[1:] if primitive is jax.lax.select_n_p else in_dtypes[1:2]
                  if primitive is jax.lax.clamp_p else in_dtypes)
        first = values[0]
        out_dt = first if all(value == first for value in values[1:]) else None
    return _priced(primitive, params, shapes, np.broadcast_shapes(*shapes), on, out_dt, in_dtypes=in_dtypes)


def _product(left: tuple[int, ...], right: tuple[int, ...], params, product,
             on: GpuTarget) -> tuple[Work, int]:
    """A product's arithmetic as the kernels' counter prices it (`_operation_work`: its FLOPs in the mode
    and passes it multiplies in on `on`, the price's target), and its result's elements: the
    batch, the left's free axes, the right's free axes, its operands at their dtypes and its result at the
    one it makes (`terms.Product.made`, JAX's own rule: a bfloat16 by a float16 product is bfloat16, which
    NumPy's promotion refuses)."""
    (contracted, right_contracted), (batch, right_batch) = params["dimension_numbers"]
    extents = (*(left[axis] for axis in batch),
               *(size for axis, size in enumerate(left) if axis not in (*contracted, *batch)),
               *(size for axis, size in enumerate(right) if axis not in (*right_contracted, *right_batch)))
    inputs = [jax.ShapeDtypeStruct(extent, jnp.dtype(dtype))
              for extent, dtype in zip((left, right), product.operands, strict=True)]
    outputs = [jax.ShapeDtypeStruct(extents, product.made)]
    done = _operation_work(jax.lax.dot_general_p, inputs, outputs, params, on)
    return done, math.prod(extents)


CUBLAS_PADDING: tuple[tuple[tuple[int, int], np.dtype, int], ...] = (
    ((7, 0), np.dtype(np.int8), 4), ((7, 0), np.dtype(np.float16), 8), ((8, 0), np.dtype(jnp.bfloat16), 8))
"""XLA's padding of a product cuBLAS runs (`CublasPadForGemms`'s `CublasPaddingRequirements`,
xla/backends/gpu/hlo/transforms/cublas_pad_for_gemms.cc): on a GPU of at least the compute capability, a
product of two operands of the dtype has its operands' and its result's two matrix axes padded to a multiple
of the count, each padded value a copy, the result sliced back."""


def _cublas(left: tuple[int, ...], right: tuple[int, ...], params, product,
            on: GpuTarget) -> tuple[tuple[int, ...], tuple[int, ...], dict, Work] | None:
    """The product cuBLAS runs where XLA pads a product's operands for it on `on` (`CUBLAS_PADDING`): its
    operands as XLA's canonical dot holds them, the batch's axes, the free ones' and the contracted ones' each
    merged into one, the two matrix axes padded; their dimension numbers; and the copies the padding makes,
    each operand whose matrix axes are no multiple of the count and the result where its own are not, each a
    kernel that writes it and read once after. None where XLA pads none: a target of no CUDA capability,
    operands of another dtype or of two, matrix axes already multiples, or a vector's product, which cuBLAS
    takes as it is (`IsCublasSupportedMatMul`)."""
    from dew.nn.kernels import targets

    capability = targets.capability(on.generation)
    dtypes = set(product.operands)
    multiple = next((count for least, dtype, count in CUBLAS_PADDING
                     if capability is not None and capability >= least and dtypes == {dtype}), None)
    (contracted, right_contracted), (batch, right_batch) = params["dimension_numbers"]
    rows = math.prod(size for axis, size in enumerate(left) if axis not in (*contracted, *batch))
    columns = math.prod(size for axis, size in enumerate(right)
                        if axis not in (*right_contracted, *right_batch))
    if multiple is None or 1 in (rows, columns):
        return None
    batched, depth = math.prod(left[axis] for axis in batch), math.prod(left[axis] for axis in contracted)

    def padded(size: int) -> int:
        return -(-size // multiple) * multiple

    (operand,) = dtypes
    copies = [batched * padded(first) * padded(second) * itemsize for first, second, itemsize in (
        (rows, depth, operand.itemsize), (depth, columns, operand.itemsize),
        (rows, columns, product.made.itemsize)) if (padded(first), padded(second)) != (first, second)]
    if not copies:
        return None
    return ((batched, padded(rows), padded(depth)), (batched, padded(depth), padded(columns)),
            {**params, "dimension_numbers": (((2,), (1,)), ((0,), (0,)))},
            Work(device_bytes=2.0 * sum(copies), kernels=float(len(copies))))


def work(graph: EGraph, node, region: Region, held: dict | None, on: GpuTarget) -> Work:
    """`node`'s work alone (the cost vocabulary, the module's account): its arithmetic the kernels' counter's
    for its primitive (`_operation_work`, the one rule: a product's FLOPs in its mode and passes, a
    reduction's operations an operand element, a special function's exponentials and a conversion's
    conversions, any other elementwise operation's operations, a clamp's two, a layout change none, a
    primitive no rule prices its elements unpriced, `Work.unpriced_operations`); an equation outside the
    language that a region reads as a leaf is still priced for the arithmetic it computes (row 8964).
    XLA fusion's accounting beside it: an operand's (a leaf's) bytes, at its dtype's element size, read
    from device memory once however many values read it (extraction prices a shared node once), and
    nothing else of device memory, as XLA's fusion reads a program's inputs once (a sibling reduction's too)
    and keeps its fused intermediates on chip; the bytes a product's operands are staged in (the tile walk's,
    at their dtypes'
    sizes); a reduction and a product each a kernel of XLA's fusion, its root (elementwise work fuses into
    it); a contracted multiply nothing, its reader's fused multiply-add computing it (`rules._contracted`);
    a declaration's own rescale an exponential an element. What XLA's fusion keeps on chip
    (`Work.kept_bytes`, a TPU's VMEM traffic, row 7283): a leaf's bytes read once into the vector registers,
    a reduction's and a product's result written once and read once by its reader (a product's at its
    result's dtype, a reduction's at a vector lane's four bytes an element, `LANE_BYTES`),
    and elementwise work fused into a kernel none, its values in the registers. Priced on `on` (the
    schedule's target)."""
    # Each branch reads the node's constructor (`terms.args_of`: a reference compared, no argument decoded)
    # and decodes the arguments of the one it is alone: a call no branch prices (a bundle of roots, a vector)
    # decodes none.
    if (args := args_of(node, Term.leaf)) is not None:
        # The leaf's own shape from its region (a callback may read no table at a node it was not given).
        leaf = key(node)
        extent = region.extents.get(leaf)
        if extent is None:
            return Work()
        stored = math.prod(extent) * region.dtypes[leaf].itemsize
        read = Work(device_bytes=stored, kept_bytes=stored)
        outside = region.made_by.get(integer(args[0]))
        if outside is None or not programs.entrywise(outside.equation.primitive):
            return read
        equation = outside.equation
        return read + _operation_work(equation.primitive, [atom.aval for atom in equation.invars],
                                      [variable.aval for variable in equation.outvars], equation.params, on)
    if (args := args_of(node, Term.reduce)) is not None:
        operand = shape_of(graph, args[0], held)
        if operand is None:
            return Work(kernels=1.0)
        primitive, params = region.params[integer(args[3])]
        # Its value: its operand's unreduced extents (an empty reduction's too).
        unreduced = tuple(size for axis, size in enumerate(operand) if axis not in params["axes"])
        in_dt = dtype_of(graph, args[0], held)
        return (_priced(primitive, params, [operand], unreduced, on, in_dt, in_dtypes=[in_dt])
                + Work(kernels=1.0, kept_bytes=kept(math.prod(unreduced))))
    if (args := args_of(node, Term.dot)) is not None:
        left, right = (shape_of(graph, operand, held) for operand in args[:2])
        if left is None or right is None:
            return Work()
        index = integer(args[2])
        _, params = region.params[index]
        product = region.products[index]
        done, elements = _product(left, right, params, product, on)
        copies = Work()
        # Where XLA pads its operands for cuBLAS, the padded product cuBLAS runs and the copies beside it.
        if (padded := _cublas(left, right, params, product, on)) is not None:
            left, right, params, copies = padded
            done, _ = _product(left, right, params, product, on)
        read = sum(math.prod(extent) * np.dtype(dtype).itemsize
                   for extent, dtype in zip((left, right), product.operands, strict=True))
        return done + copies + Work(shared_bytes=read, kernels=1.0,
                                    kept_bytes=kept(elements, product.made.itemsize))
    binary = args_of(node, Term.binary)
    if (paired := binary if binary is not None else args_of(node, Term.compare)) is not None:
        operation = text(paired[1]) if binary is not None else None
        if operation == RESCALE:
            # A declaration's own rescale of two anchors (`derive.Reduction.rescale`): an exponential an
            # element.
            shapes = _shapes(graph, (paired[0], paired[2]), held)
            return Work() if shapes is None else Work(exponentials=math.prod(np.broadcast_shapes(*shapes)))
        if operation == CONTRACTED["mul"]:
            # Its reader's fused multiply-add computes it (`rules._contracted`).
            return Work()
        # Each other elementwise operation by its primitive, its parameters' entry (`Region.params`).
        param = paired[3]
        primitive, params = region.params[integer(param)]
        return _elementwise(graph, primitive, params, (paired[0], paired[2]), held, on, parameter=param,
                            predicate=binary is None)
    if (args := args_of(node, Term.unary)) is not None:
        param = args[2]
        return _elementwise(graph, *region.params[integer(param)], args[:1], held, on, parameter=param)
    if (args := args_of(node, Term.convert)) is not None:
        param = args[1]
        return _elementwise(graph, *region.params[integer(param)], args[:1], held, on, parameter=param)
    # A selection's and a clamp's their own. A layout change computes nothing.
    for constructor, primitive in ((Term.select, jax.lax.select_n_p), (Term.clamp, jax.lax.clamp_p)):
        if (args := args_of(node, constructor)) is not None:
            return _elementwise(graph, primitive, {}, args[:3], held, on)
    return Work()


LANE_BYTES = 4
"""The bytes a reduction's result element takes in what XLA's fusion keeps on chip (`work`): a vector lane's,
32 bits, the width a TPU's vector unit reduces in."""


def kept(elements: float, itemsize: float = LANE_BYTES) -> float:
    """The bytes a kernel's result of `elements` of `itemsize` moves on chip (`Work.kept_bytes`): written
    once by the kernel and read once by its reader, the one rule of every kernel's result `work` and the chunk
    forms (`dew.algebra.linear_scan`) price."""
    return 2.0 * elements * itemsize

def product_work(rows: int, depth: int, columns: int, *, count: int = 1, dtype=jnp.float32,
                 precision: jax.lax.PrecisionLike = None, on: GpuTarget) -> Work:
    """`count` products of `[rows, depth] @ [depth, columns]` operands of `dtype` at `precision` (the default
    where unstated), in the mode and passes they multiply in on `on` (the price's target,
    `product_modes.product_mode`, the kernels' counter's and `work`'s one rule), each a kernel of XLA's
    fusion, its root, its result of `dtype` kept on chip, written and read (`work`'s products): a chunk
    form's products (`dew.algebra.linear_scan`, at the precision they run at), Dew's fp32 products."""
    field, passes = product_mode(precision, dtype, dtype, on)
    held = Work(kernels=float(count), kept_bytes=kept(rows * columns * count, np.dtype(dtype).itemsize))
    return held + kernel_cost.multiplied(field, 2.0 * rows * depth * columns * count * passes)


@dataclasses.dataclass(frozen=True, eq=False)
class Seconds:
    """A form's work and the seconds its schedule gives it, as extraction adds and compares it
    (`extract.Linear`): the work summed, compared by the seconds the schedule gives the sum and the `extra`
    seconds beside it, which no rate prices (a reading the derivation left, infinite, `derive`; a stable
    proposal's risk, `RISK`), ties broken by the schedule's `tiebreak` (`Walk`'s: its units' seconds in
    series; `Fused`'s none), its `key`, taken where it is compared (extraction adds far more than it
    compares); two works of one key are equal, so every pair compares."""

    work: Work
    schedule: Schedule = dataclasses.field(repr=False)
    extra: float = 0.0

    @functools.cached_property
    def key(self) -> tuple[float, float]:
        return self.schedule(self.work) + self.extra, self.schedule.tiebreak(self.work)

    @property
    def value(self) -> float:
        return self.key[0]

    def __add__(self, other: Seconds) -> Seconds:
        return Seconds(self.work + other.work, self.schedule, self.extra + other.extra)

    def levels(self) -> tuple[Level, ...]:
        """Its seconds and its tie, as extraction composes them node by node (`extract.Linear`): the
        schedule's pieces and span (`Schedule.pieces`, `spanned`) beside its `extra`, then its tiebreak."""
        return (Level(self.schedule.pieces(self.work), self.schedule.spanned(self.work), self.extra),
                Level((self.schedule.tiebreak(self.work),)))

    def __eq__(self, other) -> bool:
        return isinstance(other, Seconds) and self.key == other.key

    def __lt__(self, other: Seconds) -> bool:
        return self.key < other.key

    def __le__(self, other: Seconds) -> bool:
        return self.key <= other.key

    def __gt__(self, other: Seconds) -> bool:
        return self.key > other.key

    def __ge__(self, other: Seconds) -> bool:
        return self.key >= other.key

    def __hash__(self) -> int:
        return hash(self.key)


class Schedule(Protocol):
    """A schedule (the module's account): the seconds it gives a work, the larger of its `pieces` and its
    span's (`spanned`), each piece linear in the work, which extraction sums node by node (`extract.Level`);
    what tells two works of one time apart, linear too; and the work it gives no time, at a rate its target
    states none of (`templates.cost.units`). Its `facts`, the target it prices on, a node's work's too
    (`model`)."""

    @property
    def facts(self) -> GpuTarget: ...

    def pieces(self, done: Work) -> tuple[float, ...]: ...

    def spanned(self, done: Work) -> float: ...

    def __call__(self, done: Work) -> float: ...

    def tiebreak(self, done: Work) -> float: ...

    def unpriced(self, done: Work) -> tuple[float, ...]: ...


def cheaper(form: Seconds, than: Seconds) -> bool:
    """Whether `form` is cheaper than `than` on every device its schedule's facts describe: fewer seconds,
    and no more work at a rate its target states none of (a TPU's vector and transcendental units), which
    then costs no more whatever that rate is."""
    pairs = zip(form.schedule.unpriced(form.work), than.schedule.unpriced(than.work), strict=True)
    return form.value < than.value and all(mine <= theirs for mine, theirs in pairs)


@dataclasses.dataclass(frozen=True)
class Fused:
    """XLA's schedule (the compile-time pass's): a reduction or a product reads its operands in one pass over
    device memory and elementwise work fuses into its consumer, costing its units' work, each at the whole
    device's rate (`templates.cost.rates`), in series, what its kernels keep on chip a TPU's VMEM traffic at
    its rate (`Work.kept_bytes`, row 7283), and each kernel the part's fixed latency (its launch and first
    byte, `Measured.fixed`; row 4081: a small fusion's time is that latency, 0.02 of it priced without), or
    its span at a loop iteration's latency where longer (the work-span model,
    `templates.cost.spanned`); no tie to break."""

    facts: GpuTarget

    def pieces(self, done: Work) -> tuple[float, ...]:
        fixed = self.facts.fixed_seconds
        return (sum(kernel_cost.units(done, kernel_cost.rates(self.facts, device=True))[0])
                + (0.0 if fixed is None else done.kernels * fixed),)

    def spanned(self, done: Work) -> float:
        return kernel_cost.spanned(done, kernel_cost.step_latency(self.facts, device=True))[0]

    def __call__(self, done: Work) -> float:
        return max(*self.pieces(done), self.spanned(done))

    def tiebreak(self, done: Work) -> float:
        del done
        return 0.0

    def unpriced(self, done: Work) -> tuple[float, ...]:
        latency, fixed = kernel_cost.step_latency(self.facts, device=True), self.facts.fixed_seconds
        return (*kernel_cost.units(done, kernel_cost.rates(self.facts, device=True))[1],
                kernel_cost.spanned(done, latency)[1], done.kernels if fixed is None else 0.0)


def fused(facts: GpuTarget) -> Fused:
    """XLA's schedule over `facts` (`Fused`)."""
    return Fused(facts)


@dataclasses.dataclass(frozen=True)
class Walk:
    """A template's tile walk (`templates.cost.walked`): a tile's work on its program, its units
    overlapped, its operands staged; its device bytes the launch's, which no form of its algebra changes.
    Two forms of one overlapped time are told apart by their units' seconds in series (`tiebreak`): the
    lighter leaves its units more of the step another form's work would take."""

    facts: GpuTarget

    def pieces(self, done: Work) -> tuple[float, ...]:
        # Its units as they issue apart (`templates.cost.grouped`: a TPU core's vector and transcendental
        # work one sequencer's), so the longest is the walk's price as `walked` takes it.
        on_units = kernel_cost.units(done, kernel_cost.rates(self.facts, device=False))[0]
        return tuple(kernel_cost.grouped(on_units, self.facts))

    def spanned(self, done: Work) -> float:
        # The walk's longest dependent path, the peak its greedy price reads too (`templates.cost.path`).
        return kernel_cost.path(done, self.facts)

    def __call__(self, done: Work) -> float:
        return kernel_cost.walked(done, self.facts)

    def tiebreak(self, done: Work) -> float:
        return sum(kernel_cost.units(done, kernel_cost.rates(self.facts, device=False))[0])

    def unpriced(self, done: Work) -> tuple[float, ...]:
        latency = kernel_cost.step_latency(self.facts, device=False)
        return (*kernel_cost.units(done, kernel_cost.rates(self.facts, device=False))[1],
                kernel_cost.spanned(done, latency)[1])


def walk(facts: GpuTarget) -> Walk:
    """The template's tile walk's schedule over `facts` (`Walk`)."""
    return Walk(facts)


def model(region: Region, schedule: Schedule) -> DagCostModel[Seconds]:
    """Each node's work (`work`) under `schedule`; extraction adds them, once a shared node. A node is priced
    from its operands' shapes, the e-classes the extractor hands its callback, and its parameters
    (`region`'s), once a model (`_worked`): every extraction under it prices a node it priced before as it
    did, the e-classes it reads stating one shape and dtype however the graph grows between them."""
    held: dict = {}

    def marginal(graph: EGraph, node) -> Seconds:
        return Seconds(_worked(graph, node, region, held, schedule.facts), schedule)

    return DagCostModel(marginal_cost=marginal, identity=Seconds(Work(), schedule))


def _worked(graph: EGraph, node, region: Region, held: dict, on: GpuTarget) -> Work:
    """`node`'s work (`work`), kept in `held` by the node (`terms.key`: its constructor and the e-classes it
    reads), beside the shapes and dtypes `work` keeps there."""
    named = ("work", key(node))
    if (done := held.get(named)) is None:
        done = held[named] = work(graph, node, region, held, on)
    return done


RISK = {"log": 1.0, "sub": 1e-3}
"""What a node of the stable proposal (`stable`) costs beside its time, in seconds: a logarithm whose value
is rounded into what follows it, a difference that may cancel its operands' digits. A proposal, not a choice:
dev time measures every candidate's error (`dew.algebra.error.choose`)."""


def stable(region: Region, schedule: Schedule) -> DagCostModel[Seconds]:
    """The program's model (`model`) with each node of a rounding risk priced up (`RISK`), so its cheapest
    forms are the ones the stable rules wrote: the candidate dev time proposes for its accuracy."""
    held: dict = {}

    def marginal(graph: EGraph, node) -> Seconds:
        done = _worked(graph, node, region, held, schedule.facts)
        for constructor in (Term.unary, Term.binary):
            if (args := args_of(node, constructor)) is not None:
                # Each operation's name follows its first operand; a fused multiply-add's is its primitive's.
                risk = RISK.get(BOUND_AS.get(text(args[1]), text(args[1])), 0.0)
                return Seconds(done, schedule, risk)
        return Seconds(done, schedule)

    return DagCostModel(marginal_cost=marginal, identity=Seconds(Work(), schedule))
