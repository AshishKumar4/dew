"""GEMM's check-1 matrix (tests/kernel_matrix.py): each grouped-matmul kernel's training step on par with the
reference: Rime's launches on a CUDA GPU, a word-packed matrix's (a lossless bf16 window's or ternary
weights') reading its words where they lie (`WORDS`), a case's `kernel` (`KERNELS`). A
TPU's grouped and dense products are XLA's (`ragged_dot`, `dot`), the reference itself, so the TPU tier has no
GEMM cells.

Each cell runs `gemm.gemm` as a user's training step does, the forward and its reverse mode in one program,
so the products' launches and the hooks' VJPs run in the program a step builds around them. The output and
the gradient of every differentiable input (`reference_error.with_gradients`, a drawn cotangent) are held to
the reference path's (check 1), the same call with the route forced to XLA's ragged dot, from the plain
formula in float64: a product masked by each row's group, its hook applied. The cells run the one
`generation.CHOICES` entry the call reports, `grouped_matmul`; the epilogue hooks are the call's own
arguments. `gemm_epilogue`, which selects a projection's stated consumer (`fused_gemm.EPILOGUE`), runs in the
stored squares' cells (`a_projections_stored_squares_are_on_par`, tests/test_gpu_gemm.py's): a projection
summing its rounded rows' squares in its launch for the RMS norm after it, held to the rows squared and
summed after XLA's product.

The route is the case's kernel where it takes every product of the step, named
(`generation.chosen(grouped_matmul=kernel)`: the selector's own pick of a draw's decode rows is XLA's dot,
so the default route would hold those against XLA);
a named kernel that refuses any product raises, so where one does (a hook whose cotangent is wider than the
rows, a row scale's or a SwiGLU's, whose input and kernel gradients multiply it by the matrix in fp32, which
no Rime launch takes) the selector's own pick is the route, and the case is served where its forward is the
kernel's. What the route serves is read from the selector, not listed (`supported`): the step traced
abstractly as the generation a case names, which the selector's requirements of each product answer. A
word-packed matrix is multiplied by its own op's product (`gemm.window_product`,
`gemm.ternary_weight_product`), whose kernels are Rime's read of its words and XLA's, on the selector's own
route: its rows' gradient is a plain product of the step's.
"""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, Mesh
from kernel_matrix import AXES, matrix_cell, ran_alone
from reference_error import assert_as_exact, with_gradients

from dew.mesh import DEFAULT_RULES
from dew.nn.kernels import gemm, generation, grouped_matmul, selection, targets
from dew.nn.kernels._gemm import ternary, window
from dew.nn.kernels.formats import Bf16Window, TernaryWeights
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.sharding import placing

ROWS, DEPTH, WIDTH = 256, 256, 384
SIZES = (100, 0, 156)
"""A grouped call's three groups' rows: an empty one between two, covering every row."""
SEEDS = 8
REFERENCE = "xla"
"""The selector's name for XLA's ragged dot, the reference path's route."""
CHOICES = frozenset({"grouped_matmul", "gemm_epilogue"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that its routes run its case's kernel
(`KERNELS`) and that any choice outside `CHOICES` runs at XLA, which none does."""
KERNELS = {"grouped_matmul": frozenset({"rime", "apart"}), "gemm_epilogue": frozenset({"fused"})}
"""The kernels under test of each choice the cells run, a cell its case's `kernel`: Rime's launches, a
word-packed matrix's reading its words (`WORDS`) among them, a paired call's products apart by name
(`grouped_matmul.PRODUCTS_APART`, as a coded expert layer's are, `coded_launches.CODED`), and the stored
squares' epilogue in them."""
SQUARED = (("sm100", "bfloat16"), ("sm100", "float16"))
"""The stored squares' cells (`a_projections_stored_squares_are_on_par`), a GPU and the rows' dtype each:
every 16-bit dtype the epilogue takes, on the tier's GPU whose Rime launch stores summed outputs (a
Blackwell's; an H100's and an A100's store none, their norms reading their rows)."""
WORDS = {"window": window.WINDOW, "ternary": ternary.TERNARY_WEIGHT}
"""The word-packed matrices a case's `matrix` names beside the layouts, by their products' op: a lossless bf16
window (`Bf16Window`) and ternary weights (`TernaryWeights`), each a dense `[depth, width]` matrix its own op
multiplies (`_words`), taking no hook."""
WORD_CASE = ("dense", "plain", "bfloat16")
"""The form, hook and dtype of a word-packed matrix's case: a dense call of bfloat16 rows, no hook."""


def _op(case: dict[str, str]) -> selection.Op:
    """The selector of `case`'s product: its word-packed matrix's op, else the grouped selector."""
    return WORDS.get(case["matrix"], grouped_matmul.GROUPED)


@functools.cache
def _words(matrix: str):
    """The word-packed `matrix`'s product of the rows, its packed matrix one draw's (a frozen weight, held
    across the cells' draws), and its values in float64."""
    weights = np.random.default_rng(5387).normal(size=(DEPTH, WIDTH)) / np.sqrt(DEPTH)
    if matrix == "window":
        packed = Bf16Window.of(np.asarray(weights, jnp.bfloat16))

        def product(x, **options):
            return gemm.window_product(x, packed, **options)
    else:
        packed = TernaryWeights.of(jnp.asarray(weights, jnp.float32), scale=jnp.float32(0.5))

        def product(x, **options):
            return gemm.ternary_weight_product(x, packed, quantize_activations=False, **options)
    return product, np.asarray(packed.decoded(jnp.float32), np.float64)


def _matrices(case: dict[str, str]) -> tuple[int, ...]:
    """`case`'s matrix: `[groups, depth, width]` under a grouped call, without the groups axis under a dense
    one, its last two axes swapped where it is K-major (`transpose_rhs`)."""
    shape = (WIDTH, DEPTH) if case["matrix"] == "k-major" else (DEPTH, WIDTH)
    return (len(SIZES), *shape) if case["form"] == "grouped" else shape


def _hook_shapes(case: dict[str, str]) -> tuple[tuple[int, ...], ...]:
    """The shapes of the operands `case`'s hook takes beside the product's: a bias a group, a scale a row, a
    second matrix of the first's shape, or none."""
    return {"plain": (), "bias": ((len(SIZES), WIDTH) if case["form"] == "grouped" else (WIDTH,),),
            "row-scale": ((ROWS,),), "paired": (_matrices(case),)}[case["hook"]]


def _biased(acc, bias):
    """The bias hook: the accumulator plus a column vector (a group's, under a grouped call)."""
    return acc + bias


def _scaled(acc, scale):
    """The row-scale hook: each row of the accumulator times its scale."""
    return acc * scale[:, None]


def _gated(gate, up):
    """The paired hook: SwiGLU of the two accumulators."""
    return jax.nn.silu(gate) * up


def _operands(case: dict[str, str], extras: tuple) -> dict:
    """The keyword arguments `gemm.gemm` takes `case`'s hook through, over its drawn `extras`: one function
    a hook, so every case's call of it is the one the template's analyses of a hook are kept for."""
    grouped = case["form"] == "grouped"
    match case["hook"]:
        case "bias":
            axes = ("groups", "columns") if grouped else ("columns",)
            return {"epilogue": Hook(_biased, (Side(extras[0], axes),))}
        case "row-scale":
            return {"epilogue": Hook(_scaled, (Side(extras[0], ("rows",)),))}
        case "paired":
            return {"epilogue": Hook(_gated), "paired": extras[0]}
    return {}


def _call(case: dict[str, str], kernel: str | None):
    """`case`'s `gemm.gemm` call as a function of its operands (the rows, the matrix, then the hook's), its
    grouped selector named `kernel` (the template's or the reference's route), or deciding where None."""
    dtype = jnp.dtype(case["dtype"])
    if case["matrix"] in WORDS:
        product, _ = _words(case["matrix"])

        def words(x):
            with generation.chosen(grouped_matmul=kernel) if kernel else contextlib.nullcontext():
                return product(x, out_dtype=dtype)

        return words

    def call(x, matrix, *extras):
        sizes = jnp.asarray(SIZES, jnp.int32) if case["form"] == "grouped" else None
        with generation.chosen(grouped_matmul=kernel) if kernel else contextlib.nullcontext():
            return gemm.gemm(x, matrix, sizes, transpose_rhs=case["matrix"] == "k-major", out_dtype=dtype,
                             **_operands(case, extras))

    return call


def grouped_product(x, matrix):
    """Each row's product with its group's matrix `[groups, depth, width]` (`SIZES`), by a mask over the
    groups: the grouped product as written, for the matrices' float64 truths."""
    return jnp.einsum("rg,rk,gkn->rn", jax.nn.one_hot(_groups(), len(SIZES), dtype=x.dtype), x, matrix)


def _plain(case: dict[str, str]):
    """`case`'s call as the plain formula: each row's product with its group's matrix, by a mask over the
    groups (a dense call's one matrix whole), then the hook. Its operands are the draws' own dtype's values,
    so a float64 run of it needs no rounding first."""
    if case["matrix"] in WORDS:
        _, values = _words(case["matrix"])
        return lambda x: x @ jnp.asarray(values, x.dtype)

    def product(x, matrix):
        matrix = jnp.swapaxes(matrix, -1, -2) if case["matrix"] == "k-major" else matrix
        return x @ matrix if case["form"] == "dense" else grouped_product(x, matrix)

    def plain(x, matrix, *extras):
        out = product(x, matrix)
        match case["hook"]:
            case "bias":
                return out + (extras[0][_groups()] if case["form"] == "grouped" else extras[0])
            case "row-scale":
                return out * extras[0][:, None]
            case "paired":
                return jax.nn.silu(out) * product(x, extras[0])
        return out

    return plain


def _groups() -> jax.Array:
    """Each row's group, the rows in order."""
    return jnp.asarray(np.repeat(np.arange(len(SIZES)), SIZES))


def _spec(case: dict[str, str]) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The shapes and dtypes of `case`'s operands: the rows, the matrix, the hook's (a paired one's matrix in
    the dtype, a bias and a scale fp32), and the output's cotangent last; a word-packed matrix's product's the
    rows and the cotangent alone, its matrix its own (`_words`)."""
    dtype = jnp.dtype(case["dtype"])
    rows, cotangent = jax.ShapeDtypeStruct((ROWS, DEPTH), dtype), jax.ShapeDtypeStruct((ROWS, WIDTH), dtype)
    if case["matrix"] in WORDS:
        return rows, cotangent
    hooked = [jax.ShapeDtypeStruct(shape, dtype if case["hook"] == "paired" else jnp.float32)
              for shape in _hook_shapes(case)]
    return rows, jax.ShapeDtypeStruct(_matrices(case), dtype), *hooked, cotangent


def _drawn(case: dict[str, str]):
    """A draw of `case`'s operands by seed: unit Gaussians in each one's dtype, a matrix (the paired one too)
    scaled to unit sums, and a scale positive, between a half and two."""
    def draw(seed: int):
        rng = np.random.default_rng(seed)

        def normal(spec, scale: float = 1.0):
            return jnp.asarray(rng.normal(size=spec.shape) * scale, spec.dtype)

        if case["matrix"] in WORDS:
            return tuple(map(normal, _spec(case)))
        x, matrix, *hooked, dout = _spec(case)

        if case["hook"] == "row-scale":
            hooks = [jnp.asarray(rng.uniform(0.5, 2.0, size=spec.shape), spec.dtype) for spec in hooked]
        else:
            hooks = [normal(spec, 1 / np.sqrt(DEPTH) if case["hook"] == "paired" else 1.0) for spec in hooked]
        return normal(x), normal(matrix, 1 / np.sqrt(DEPTH)), *hooks, normal(dout)

    return draw


def _mesh(name: str) -> AbstractMesh:
    """An abstract mesh of one of `name`'s devices, which a GPU's and a TPU's lowering read their target from
    on any host."""
    if targets.capability(name) is not None:
        return generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), name)
    device = AbstractDevice(device_kind=generation.gpu_target(name).device_kind, num_cores=1, platform="tpu")
    return AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)


def _reported(case: dict[str, str], kernel: str | None, *,
              forward: bool) -> list[str] | selection.KernelRefused:
    """The kernels the grouped selector reports, in order, for `case`'s call (its training step, unless
    `forward`) named `kernel`, traced abstractly as `case`'s generation within an abstract mesh of one of its
    devices (`generation.assumed`); the refusal where the named kernel refuses a product."""
    call = _call(case, kernel)
    spec = _spec(case)
    with (generation.assumed(case["generation"]), jax.sharding.use_abstract_mesh(_mesh(case["generation"])),
          generation.routes() as routes):
        try:
            jax.eval_shape(call if forward else with_gradients(call), *(spec[:-1] if forward else spec))
        except selection.KernelRefused as refusal:
            return refusal
    return [route.kernel for route in routes if route.choice == "grouped_matmul"]


def route_of(case: dict[str, str]) -> str | None:
    """The kernel the cell names for `case`'s route (its `kernel`), or None where the selector decides: the
    case's kernel where it takes every product of the training step, the forward, the input gradient and the
    kernel gradient (one that does not, named, raises)."""
    reported = _reported(case, case["kernel"], forward=False)
    return case["kernel"] if isinstance(reported, list) and set(reported) == {case["kernel"]} else None


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its forward is a launch of its kernel's
    (`route_of`: the whole step's, or the selector's own pick of the forward, which is no declared cell's old
    route, and not the paired product's two apart). A case's kernel is one of its product's selector's
    (`_op`), so a word-packed matrix's op serves no layout's matrix and the grouped selector no word-packed
    one; and a word product rounds its rows to bfloat16, a dense call's, its launch taking no hook."""
    if case["kernel"] not in {kernel.name for kernel in _op(case).kernels}:
        return False
    if case["matrix"] in WORDS and (case["form"], case["hook"], case["dtype"]) != WORD_CASE:
        return False
    forward = _reported(case, route_of(case), forward=True)
    return isinstance(forward, list) and forward[:1] == [case["kernel"]]


CASES = (
    ('sm90', 'rime', 'dense', 'n-major', 'plain', 'bfloat16'),
    ('sm80', 'rime', 'grouped', 'k-major', 'bias', 'float16'),
    ('sm90', 'rime', 'dense', 'k-major', 'row-scale', 'float16'),
    ('sm80', 'rime', 'dense', 'window', 'plain', 'bfloat16'),
    ('sm80', 'rime', 'grouped', 'n-major', 'row-scale', 'bfloat16'),
    ('sm90', 'rime', 'dense', 'ternary', 'plain', 'bfloat16'),
    ('sm90', 'rime', 'dense', 'n-major', 'bias', 'bfloat16'),
    ('sm90', 'rime', 'grouped', 'n-major', 'plain', 'float16'),
    ('sm90', 'rime', 'dense', 'k-major', 'plain', 'bfloat16'),
    ('sm90', 'rime', 'dense', 'window', 'plain', 'bfloat16'),
    ('sm80', 'rime', 'dense', 'ternary', 'plain', 'bfloat16'),
    ('sm90', 'rime', 'dense', 'n-major', 'paired', 'bfloat16'),
    ('sm80', 'rime', 'grouped', 'k-major', 'paired', 'float16'),
    ('sm90', 'apart', 'dense', 'n-major', 'paired', 'bfloat16'),
    ('sm80', 'apart', 'grouped', 'k-major', 'paired', 'float16'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("gemm")`, regenerated where the axes or the route's support change)."""


@matrix_cell("gemm", CASES)
def a_gemm_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The route's training step of `case` on its accelerator on par with the reference path's (check 1):
    the output and the gradients of the rows, the matrix and the hook's operands, from the plain formula in
    float64; its routes run its case's kernel (`KERNELS`)."""
    combination = dict(zip(AXES["gemm"], case, strict=True))
    route = route_of(combination)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_call(combination, route))),
                        jax.jit(with_gradients(_call(combination, REFERENCE))), _drawn(combination),
                        "-".join(case), seeds=SEEDS, truth_fn=with_gradients(_plain(combination)))
    ran_alone(routes, ("grouped_matmul", combination["kernel"]), CHOICES)


def _squared(epilogue: str, interpret: bool):
    """A projection of rows by a `[DEPTH, WIDTH]` matrix beside its rounded rows' sums of squares, which the
    RMS norm after it reads (`projections.squared_product`), as `run(x, matrix) -> (rows, sums)`, the sums
    carrying no gradient: `fused` stores the sums in Rime's launch, its epilogue's (`gemm_epilogue`); `xla`
    squares and sums the rows after XLA's product."""
    from dew.nn.kernels.projections import squared_product
    from dew.nn.norms import RMSNorm

    def run(x, matrix):
        if epilogue == "xla":
            with generation.chosen(grouped_matmul=REFERENCE, gemm_epilogue=epilogue):
                return _squares_after(gemm.gemm(x, matrix, out_dtype=x.dtype))
        norm = RMSNorm()
        rows = jax.ShapeDtypeStruct((x.shape[0], matrix.shape[1]), x.dtype)
        read = norm.apply({"params": {"scale": jnp.ones(matrix.shape[1], jnp.float32)}}, rows,
                          method=norm.square_read)
        with generation.chosen(grouped_matmul="rime", gemm_epilogue=epilogue):
            stored = squared_product(x, matrix, None, read, precision=None, interpret_on_cpu=interpret)
        assert stored is not None, "the projection stores no squares"
        return stored.rows, stored.total

    return run


def _squares_after(rows):
    """`rows` beside their sums of squares in at least fp32, which carry no gradient."""
    wide = rows.astype(jnp.promote_types(rows.dtype, jnp.float32))
    return rows, jax.lax.stop_gradient(jnp.sum(wide * wide, axis=-1, keepdims=True))


def _squares_truth(x, matrix):
    """The projection and its sums of squares as written, in the inputs' dtype (float64 for the truth)."""
    return _squares_after(jnp.matmul(x, matrix, precision=jax.lax.Precision.HIGHEST))


def assert_compiled_stored_squares_feed_reduction(generation_name: str, dtype: str) -> None:
    """Verify the compiled Rime GEMM for `dtype` on `generation_name` emits its partial-square
    statistic tuple element and feeds it into the final total reduction rather than re-reducing
    the projected rows after the GEMM (row 20969)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import fused_gemm
    from dew.telemetry import hlo

    x = jax.ShapeDtypeStruct((ROWS, DEPTH), dtype)
    w = jax.ShapeDtypeStruct((DEPTH, WIDTH), dtype)
    compiled = lowered_for(_squared("fused", interpret=False), (x, w), generation_name).compile()
    (module,) = hlo.compiled_modules(compiled)
    entry = {op.name: op for op in hlo.instructions(module) if op.entry}
    blocks = (WIDTH // fused_gemm.SUMMED.divisor, ROWS)
    partials = {
        op.name for op in entry.values()
        if op.opcode == "get-tuple-element"
        and tuple(op.proto.shape.dimensions) == blocks
        and op.operands
        and entry[op.operands[0]].custom_call_target == "__rime$kernel"
    }
    assert partials, f"compiled {generation_name} {dtype} GEMM emitted no {blocks} partial-square statistic"
    rows_out = {
        op.name for op in entry.values()
        if op.opcode == "get-tuple-element"
        and tuple(op.proto.shape.dimensions) == (ROWS, WIDTH)
        and op.operands
        and entry[op.operands[0]].custom_call_target == "__rime$kernel"
    }
    (root,) = (op for op in entry.values() if op.root)
    assert root.opcode == "tuple" and len(root.operands) == 2, root
    seen, stack = set(), [root.operands[1]]
    while stack:
        name = stack.pop()
        if name in seen or name not in entry:
            continue
        seen.add(name)
        if name in partials:
            continue
        stack.extend(entry[name].operands)
    assert seen & partials, f"compiled {generation_name} {dtype} total does not consume GEMM partial squares"
    assert not (seen & rows_out), f"compiled {generation_name} {dtype} total re-reads projected rows"


def a_projections_stored_squares_are_on_par(generation_name: str, dtype: str, *,
                                            interpret: bool = False) -> None:
    """A projection storing its rounded rows' sums of squares in its launch (`projections.squared_product`,
    `gemm_epilogue` fused) on `generation_name`'s GPU, its rows and sums and the gradients of its rows and
    matrix on par with the rows squared and summed after XLA's product (check 1), from the plain formula in
    float64; its routes run the stored epilogue on Rime's GEMM and its compiled GEMM's partial-statistic
    output feeds the final reduction."""
    def draw(seed):
        rng = np.random.default_rng(17050 + seed)
        return (jnp.asarray(rng.standard_normal((ROWS, DEPTH)), dtype),
                jnp.asarray(rng.standard_normal((DEPTH, WIDTH)) / np.sqrt(DEPTH), dtype),
                jnp.asarray(rng.standard_normal((ROWS, WIDTH)), dtype))

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_squared("fused", interpret), has_aux=True)),
                        jax.jit(with_gradients(_squared("xla", interpret), has_aux=True)), draw,
                        f"stored squares {generation_name} {dtype}", seeds=SEEDS,
                        truth_fn=with_gradients(_squares_truth, has_aux=True))
    ran_alone(routes, ("gemm_epilogue", "fused"), CHOICES)
    assert_compiled_stored_squares_feed_reduction(generation_name, dtype)


def _projection_scope():
    """The scope a model's projections trace in (tests/test_projection_shards.py): the default logical axis
    rules, Dew's layout splitting every weight, the axes the projections declare."""
    import test_projection_shards as projections

    stack = contextlib.ExitStack()
    for context in (nn.logical_axis_rules(DEFAULT_RULES), placing(projections.LAYOUT),
                    projections._declared()):
        stack.enter_context(context)
    return stack


def _launches_here(name: str, kernel: str) -> bool:
    """Whether `kernel` takes the projection case `name` (tests/test_projection_shards.py's `CASES`) per
    shard: the case's training step, traced as an H100's (`generation.assumed`) over two of this process's
    devices in a run's mesh splitting its axis, the kernel named, in the projections' scope
    (`_projection_scope`), launches it (`generation.routes`): none where the kernel refuses the case by its
    own requirements (`selection.KernelRefused`) or where no
    launch takes the product per shard (a tensor axis's, the partitioner's; a weight stored in fp32, which the
    layer rounds once); one this host cannot lower for the GPU (`selection.Unlowerable`) decided there,
    launched."""
    import test_projection_shards as projections

    from dew.distributed.placement import MeshSpec

    case = projections.CASES[name]
    mesh = MeshSpec(**({} if case["axis"] == "data" else {case["axis"]: 2})).build(jax.devices()[:2])
    arguments = projections._draw(case)(0)
    shapes = [jax.ShapeDtypeStruct(np.shape(argument), argument.dtype,
                                   sharding=jax.NamedSharding(mesh, spec))
              for argument, spec in zip(arguments, projections._specs(case, mesh), strict=True)]
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel), _projection_scope(),
          jax.set_mesh(mesh), generation.routes() as routes):
        try:
            jax.jit(with_gradients(projections._call(case))).trace(*shapes)
        except selection.KernelRefused:
            return False
        except selection.Unlowerable:
            return True
    return kernel in {found.kernel for found in routes if found.choice == generation.Choice.GROUPED_MATMUL}


def launched_here() -> list[list[str]]:
    """Every `[case, kernel]` of the projection cases and the grouped selector's kernels whose case the kernel
    takes per shard (`_launches_here`), in this process: a projection's matrix is no word-packed one."""
    import test_projection_shards as projections

    taken = {kernel.name for kernel in grouped_matmul.GROUPED.kernels}
    return [[name, kernel] for name in projections.CASES for named in KERNELS.values()
            for kernel in sorted(named & taken) if _launches_here(name, kernel)]


LAUNCHED = """import json
import dew  # before jaxlib loads
import gemm_matrix
print(json.dumps(gemm_matrix.launched_here()))
"""
"""The process the GEMM kernels' per-shard cases are read in where this one has no two CPU devices
(`launched`)."""


@functools.cache
def launched() -> frozenset[tuple[str, str]]:
    """Every `(case, kernel)` whose case the GEMM kernel takes per shard (`launched_here`), read in a process
    of two CPU devices: this one where it is one, else a fresh one, so a host of one accelerator collects
    the cells its tests then skip (the `mesh` mark)."""
    if jax.default_backend() == "cpu" and jax.device_count() >= 2:
        return frozenset(map(tuple, launched_here()))
    from process_support import device_flags, fresh

    return frozenset(map(tuple, fresh(LAUNCHED, flags=device_flags(2), platforms="cpu")))


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): each projection case it
    launches per shard (`launched`, tests/test_projection_shards.py's `CASES`), a bf16 Dense, or two
    joined, its rows split over the case's axis under Dew's layout, each device's launch on its own rows,
    an fsdp weight gathered whole into the map."""
    import test_projection_shards as projections
    from sharded import Shard

    del choice
    return {name: Shard(with_gradients(projections._call(case)), projections._draw(case),
                        functools.partial(projections._specs, case), projections._exact(case.get("join")),
                        projections.SEEDS, case["axis"], ("all-gather",) if case["axis"] == "fsdp" else (),
                        _projection_scope)
            for name, case in projections.CASES.items() if (name, kernel) in launched()}
