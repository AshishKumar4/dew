"""Dew: a vocabulary head's IEEE fp32 product over a table stored as bf16 (row 14390): a decode step's or a
serving slot's few fp32 states times the tied embedding, `precision.head_product`'s fp32 branch. Where XLA
widens the whole table to fp32 apart from its product (a GH200's B1 MoE decode: 0.517 ms converting a
[151936, 2048] table beside its 0.341 ms product, M-AL-9c, the widened table feeding more than the head),
this launch reads the table as stored, a block of vocabulary rows a program, widens each block exactly in
registers and multiplies it into the states in IEEE fp32: Pallas Triton's F32_F32_F32 dot from a dot's rows
(`TILE_ROWS`), fp32 multiplies reduced over each step's depth for fewer. Its depth steps are summed with
TwoSum compensation as the attention template's fp32 products are (`templates.attention.kernel_dot`), whose
plain one chain held an fp32 decode step at 1.91 times XLA's tree's error (M-ET-75). Its derivative is
today's expression's (`product`'s `reference`), so a gradient through the head is unchanged.

Its selector (`HEAD`) takes it by name alone: standalone, XLA fuses the widening into its reduction
(M-NG-95b-gh200: the launch 0.753-0.864x XLA's at B32, 1.10x at B8 and 3.8-4.1x at B1 padded to a dot's
rows, before its fewer rows were multiplied elementwise); it turns on where a receipt times it ahead."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from dew.nn.derivatives import KernelGlue, contracted, declared_derivative
from dew.nn.kernels import generation, launches, selection

ROWS = 32
"""The most states the launch multiplies: a serving decode's slots (B32), a B8's and a B1's beneath."""

TILE_ROWS = 16
"""The rows a Triton dot takes at least: from them the launch multiplies by IEEE fp32 dots; fewer states,
a B1's to a B15's, are multiplied elementwise in fp32 and reduced over each step's depth (M-NG-95b-gh200:
padded to a dot's 16, a B1's head ran 3.8-4.1x XLA's fused reduction)."""

BLOCKS = {1: (128, 64, 4), 2: (128, 64, 4), 4: (64, 32, 8), 8: (64, 32, 8), 16: (32, 32, 8)}
"""Each elementwise program's rows (its states padded to a power of two): its vocabulary rows, the depth a
step reads and its warps, its products `rows x vocabulary x depth` 8K to 16K values over its threads."""

DOTTED = (128, 64, 4)
"""A dotted program's vocabulary rows, step depth and warps (`TILE_ROWS` states or more)."""

VOCAB_MAJOR = {'...d,vd->...v': True, '...d,dv->...v': False}
"""The head's subscripts the launch takes, each with whether its table lies vocabulary-major (`[V, d]`, a tied
embedding's) or depth-major (`[d, V]`, an output table's, `protocols.OutputTable`)."""


class HeadCase(NamedTuple):
    """A vocabulary head's product as its selector reads it (`HEAD`): its states' rows, depth and dtype, its
    table's vocabulary, depth and dtype, how its table lies (`VOCAB_MAJOR`, None for another einsum), and the
    mesh's automatic axes (`sharding.automatic_axes`) where it is traced."""
    rows: int
    depth: int
    states: str
    vocab: int
    table_depth: int
    table: str
    vocab_major: bool | None
    automatic: tuple[str, ...]


def case_of(states, table, subscripts: str) -> HeadCase:
    """The `HeadCase` of `states` times `table` under `subscripts`: a table of no vocabulary head's subscripts
    (a support replay's gathered rows, `bcd,bcd->bc`) its vocabulary and depth none, for its selector to hand
    to XLA's product."""
    from dew.nn.sharding import automatic_axes

    vocab_major = VOCAB_MAJOR.get(subscripts)
    vocab, depth = (0, 0) if vocab_major is None else table.shape if vocab_major else table.shape[::-1]
    return HeadCase(states.size // max(states.shape[-1], 1), states.shape[-1], jnp.dtype(states.dtype).name,
                    vocab, depth, jnp.dtype(table.dtype).name, vocab_major, automatic_axes())


def _program(rows: int) -> tuple[int, int, int, int]:
    """A launch's program for `rows` states: the rows it pads them to (a power of two, at least `TILE_ROWS`
    where dotted), its vocabulary block, the depth a step reads and its warps (`DOTTED`, `BLOCKS`)."""
    if rows >= TILE_ROWS:
        return (max(TILE_ROWS, 1 << (rows - 1).bit_length()), *DOTTED)
    padded = 1 << (rows - 1).bit_length()
    return (padded, *BLOCKS[padded])


def _whole(case: HeadCase) -> bool:
    """Whether the case's vocabulary and depth are whole blocks of its rows' program (`_program`)."""
    _, block_vocab, block_depth, _ = _program(case.rows)
    return case.depth > 0 and case.vocab % block_vocab == 0 and case.depth % block_depth == 0


HEAD_ROW = 'ledger 14390'
"""The vocabulary head's IEEE fp32 product over its bf16 table read as stored."""

HEAD: selection.Op[HeadCase] = selection.Op(generation.Choice.HEAD, (
    selection.Kernel('pallas', (
        selection.Requirement('measured', lambda case: False, "no receipt yet has the head launch beat XLA's "
                              "widened product at the rows it serves (M-NG-95b: B32 0.75-0.86x, B1 and B8 "
                              "behind before their elementwise path)", HEAD_ROW, kind='measured'),
        # A call the launch does not serve goes to XLA's product, named or not: a run naming the launch for
        # its decode steps also traces its training heads, of thousands of rows (`ROWS`).
        selection.Requirement('capability', lambda case: generation.triton_runs(),
                              "the head launch needs a GPU Pallas Triton runs on", generation.INHERENT,
                              kind='handoff'),
        selection.Requirement('einsum', lambda case: case.vocab_major is not None,
                              "the head's subscripts are none of a vocabulary head's", generation.INHERENT,
                              kind='handoff'),
        selection.Requirement('dtype', lambda case: (case.states, case.table) == ('float32', 'bfloat16'),
                              lambda case: f"{case.states} states over a {case.table} table, not fp32 over "
                                           "bf16", generation.INHERENT, kind='handoff'),
        selection.Requirement('rows', lambda case: 0 < case.rows <= ROWS,
                              lambda case: f"{case.rows} states, past the {ROWS} a launch multiplies",
                              HEAD_ROW, kind='handoff'),
        selection.Requirement('depth', lambda case: case.depth == case.table_depth and _whole(case),
                              lambda case: f"states {case.depth} deep over a table {case.table_depth} deep "
                                           f"of {case.vocab} words, not whole blocks of its program's "
                                           f"{_program(case.rows)[1:3]}", HEAD_ROW, kind='handoff'),
        selection.Requirement('per_shard', lambda case: not case.automatic,
                              lambda case: f"the mesh's {', '.join(case.automatic)} automatic: a kernel "
                                           "reads its operands whole", generation.INHERENT, kind='handoff'))),
    selection.Kernel('xla', (), generic=True)))
"""A vocabulary head's selector (`precision.head_product`'s fp32 branch over a table stored as bf16): the
launch (`product`) where named (`generation.chosen(head='pallas')`), past its measured requirement no receipt
has met yet; else XLA's widened fp32 product."""


def routed(subscripts: str, states: jax.Array, table: jax.Array, asked) -> jax.Array:
    """`precision.head_product`'s fp32 branch: `states` (fp32 or wider) times `table` under `subscripts` at
    `asked` (`precision.exact_float32`'s), through its selector (`HEAD`) where IEEE fp32 is asked over a
    table stored as bf16: the launch (`product`) where it takes it, else XLA's product, which widens the
    whole table first."""
    from dew.nn.precision import EXACT_FLOAT32, float32_einsum

    reference = functools.partial(float32_einsum, subscripts, precision=asked,
                                  preferred_element_type=states.dtype)
    if (asked == EXACT_FLOAT32 and jnp.dtype(table.dtype) == jnp.bfloat16
            and selection.select(HEAD, case_of(states, table, subscripts)).kernel == 'pallas'):
        return product(states, table, subscripts=subscripts, reference=reference)
    return reference(states, table)


def product(states: jax.Array, table: jax.Array, *, subscripts: str, reference,
            interpret: bool = False) -> jax.Array:
    """`reference(states, table)`'s logits from the launch (`launched`), its leading axes the states', and
    its derivative `reference`'s: today's XLA expression of the head, so the launch changes no gradient."""
    leading = states.shape[:-1]
    flat = states.reshape(-1, states.shape[-1])
    out = _differentiable(flat, table, subscripts, reference, interpret)
    return out.reshape(*leading, out.shape[-1])


def _value(states, table, subscripts, reference, interpret):
    del reference
    return launched(states, table, vocab_major=VOCAB_MAJOR[subscripts], interpret=interpret)


def _forward(states, table, subscripts, reference, interpret):
    # The value through the rule itself, so a derivative of the forward is the rule's too (every reverse
    # order: a launch has no derivative of its own).
    return _differentiable(states, table, subscripts, reference, interpret), (states, table)


def _backward(subscripts, reference, interpret, residuals, cotangent):
    del subscripts, interpret
    _, pulled = jax.vjp(reference, *residuals)
    return pulled(cotangent)


# The launch's derivative glue (`derivatives.KernelGlue`): its reference expression's own derivative.
_differentiable = contracted("test_a_vocabulary_heads_launch_holds_every_reverse_order")(
    declared_derivative(KernelGlue(), _value, _forward, _backward, nondiff_argnums=(2, 3, 4)))


def launched(states: jax.Array, table: jax.Array, *, vocab_major: bool, interpret: bool) -> jax.Array:
    """`states [rows, d]` (fp32, `rows <= ROWS`) times `table` (`[V, d]` where `vocab_major`, else `[d, V]`,
    bf16) as fp32 logits `[rows, V]`: a program a block of the vocabulary, its depth in steps, the rows
    padded to a power of two (to `TILE_ROWS` where they are dotted), dotted from `TILE_ROWS` rows."""
    from jax.experimental.pallas import triton as plgpu

    rows, depth = states.shape
    vocab = table.shape[0] if vocab_major else table.shape[1]
    dotted = rows >= TILE_ROWS
    padded, block_vocab, block_depth, warps = _program(rows)
    states = jnp.pad(states, ((0, padded - rows), (0, 0)))
    tabled = (pl.BlockSpec((block_vocab, depth), lambda block: (block, 0)) if vocab_major
              else pl.BlockSpec((depth, block_vocab), lambda block: (0, block)))
    out = launches.pallas_call(
        functools.partial(_kernel, steps=depth // block_depth, depth=block_depth, vocab_major=vocab_major,
                          dotted=dotted, interpret=interpret),
        grid=(vocab // block_vocab,),
        in_specs=[pl.BlockSpec((padded, depth), lambda block: (0, 0)), tabled],
        out_specs=pl.BlockSpec((padded, block_vocab), lambda block: (0, block)),
        out_shape=jax.ShapeDtypeStruct((padded, vocab), jnp.float32),
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=3),
        interpret=interpret,
        name="head_product",
    )(states, table)
    return out[:rows]


def _kernel(states_ref, table_ref, out_ref, *, steps: int, depth: int, vocab_major: bool, dotted: bool,
            interpret: bool) -> None:
    """A program's block of the logits: each depth step's IEEE fp32 product of the states and its table
    block widened exactly, dotted (`kernel_dot`, itself compensated over its 16-deep blocks) or, for fewer
    than `TILE_ROWS` states, fp32 multiplies reduced over the step's depth; the steps summed with TwoSum
    (`precision.two_sum`), the running sum's dropped parts added once at the end."""
    from dew.nn.kernels.templates.attention import kernel_dot
    from dew.nn.precision import compensated_total, two_sum

    def step(index, carried):
        total, dropped = carried
        span = pl.ds(pl.multiple_of(index * depth, depth), depth)
        rows = states_ref[:, span]
        block = (table_ref[:, span] if vocab_major else table_ref[span, :].T).astype(jnp.float32)
        part = (kernel_dot(rows, block.T, interpret) if dotted
                else jnp.sum(rows[:, None, :] * block[None, :, :], axis=-1))
        total, lost = two_sum(total, part)
        return total, dropped + lost

    zeros = jnp.zeros(out_ref.shape, jnp.float32)
    total, dropped = lax.fori_loop(0, steps, step, (zeros, zeros))
    out_ref[...] = compensated_total((total, dropped), total)
