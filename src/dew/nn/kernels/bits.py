"""Bit-level forms (docs/design/algebra.md §7): a stored word's instruction form into the registers a kernel's
arithmetic reads, a low-precision format's decode or encode, over a GPU's integer pipes, checked in with its
encoder and proven exact on every word by its tests.

A decode's layout may be free: the stored word any invertible re-encoding of the input, chosen with the form,
its encoder run once where the weights are stored and the decoder each time they are read."""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import operator
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime.facts import Work
from dew.nn.division import correctly_rounded_divide
from dew.nn.fake_quant import E2M1_MAX, E4M3_MAX, e2m1_quotient, fp8_codes, largest_peak
from dew.nn.float_bits import narrowed_float32, quiet_nan, raised_exactly, raw_fields, widened_exactly
from dew.nn.kernels.product import NVFP4

WORD = 32
"""A register's bits: every value a form computes is one 32-bit register."""

MASK = (1 << WORD) - 1


class Unit(enum.Enum):
    """The multiprocessor's pipe an instruction issues on (Nsight Compute's Kernel Profiling Guide, its
    pipelines): the ALU executes logic, shifts and every integer instruction but IMAD and IMUL, which the FMA
    pipe executes. Each takes 64 results a clock per multiprocessor of a 32-bit shift, bitwise operation and
    integer multiply-add alike, on every compute capability from 7.5 to 12.1 (the CUDA C++ Best Practices
    Guide 13, Table 5), so a form's price is its busiest unit's issues."""

    ALU = "alu"
    FMA = "fma"


class BitOp(enum.Enum):
    """An instruction of the vocabulary, as SASS names it, and the pipes that can issue it (`units`). The
    first four are GF(2)-linear maps of their operands' words (`linear`), a shift's amount and a mask
    immediates: a decode's. The rest are the integer pipes' arithmetic a form that is not linear takes (an
    encode's rounding and saturation), proven against its reference on every word (row 4050); their immediate
    an operand where they take one."""

    SHR = "shf.r.u32"      # a logical right shift: SHF on the ALU, or IMAD.HI.U32 by 2^(32-c) on the FMA pipe
    ROTR = "shf.r.w.u32"   # a right rotation: SHF's funnel shift of the word with itself, the ALU's alone
    SHL = "shl"            # a left shift: SHF.L on the ALU, or IMAD.SHL (a multiply by 2^k) on the FMA pipe
    LOP3 = "lop3"          # a mask of the XOR of one or two values: LOP3, its mask an immediate
    LOGIC = "lop3.lut"     # LOP3 of any truth table (`table`) over its values, the immediate the last operand
    IADD3 = "iadd3"        # the sum of its values and the immediate, those `table` names negated
    IMAD = "imad"          # its first value times the immediate, plus its second where it has one
    MINMAX = "imnmx"       # the least of its two values, or of its value and the immediate (`table` 1 signed,
                           # 2 the greatest)
    SAR = "shf.r.s32"      # its value shifted right by the immediate, its sign bit filling
    SHRV = "shf.r.u32.v"   # its first value shifted right by its second, 0 past 31 places (PTX clamps at 32)
    SHLV = "shf.l.u32.v"   # its first value shifted left by its second, 0 past 31 places
    CMP = "isetp"          # 1 where its first value compares to its second (or the immediate) as `table`
                           # names (`COMPARISONS`), else 0: ISETP and a SEL of it, two issues
    SEL = "sel"            # its second value where its first is not 0, else its third: ISETP and SEL, two
    PRMT = "prmt"          # each byte one of its two values' eight, the immediate's nibbles naming them
                           # (0-7: literal selection; a nibble's sign-replicating bit is not taken)

    @property
    def units(self) -> tuple[Unit, ...]:
        if self is BitOp.IMAD:
            return (Unit.FMA,)
        return (Unit.ALU, Unit.FMA) if self in (BitOp.SHR, BitOp.SHL) else (Unit.ALU,)

    @property
    def linear(self) -> bool:
        return self in (BitOp.SHR, BitOp.ROTR, BitOp.SHL, BitOp.LOP3)

    @property
    def issues(self) -> int:
        """Its instructions: a compare's or a select's two (an ISETP and a SEL), every other's one."""
        return 2 if self in (BitOp.CMP, BitOp.SEL) else 1


COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")
"""A compare's predicates (`BitOp.CMP`), its `table`'s low three bits each's index (no other code is one);
plus 8 signed."""

_FILLED = {BitOp.LOGIC: 3, BitOp.MINMAX: 2, BitOp.CMP: 2}
"""The operands an instruction reads whatever values it is given, the immediate filling the rest."""


def operands(op: BitOp, values: Sequence, immediate) -> list:
    """The operands `op` reads given `values` and its `immediate`: LOP3 three, a min, max or compare two, the
    immediate each one past the values (PTX's `lop3.b32 d, a, imm, imm`); every other its values. The one
    declaration execution (`_run`), emission (`_written`) and a development-time synthesizer's proof read,
    whatever their values are (arrays, registers' names, bit-vectors)."""
    filled = _FILLED.get(op)
    return list(values) if filled is None else [*values, *[immediate] * (filled - len(values))]


class BitStep(NamedTuple):
    """One instruction of a form: `op` over the values at `args` (0 the stored word, `i + 1` step `i`'s), its
    immediate (a shift's amount, a mask, an operand), the unit it issues on, and `table` (LOGIC's truth table
    over its operands' tables 0xF0, 0xCC and 0xAA; IADD3's operands negated, a bit apiece)."""

    op: BitOp
    args: tuple[int, ...]
    immediate: int
    unit: Unit
    table: int = 0


def _run[Words: (np.ndarray, jax.Array)](steps: Sequence[BitStep], outputs: Sequence[int], words: Words,
                                          xp) -> tuple[Words, ...]:
    """Each output (`outputs`, 0 the stored word, `i + 1` step `i`'s) of `steps` over `words`, uint32 arrays
    of `xp` (NumPy, or `jax.numpy` for a kernel's portable path): the one evaluation of a form's steps, as
    each instruction computes it, its shifts in 32 bits."""
    # Each value the type of `words`, which `xp`'s operations keep and no checker follows through them.
    values: list = [words]
    for step in steps:
        first = values[step.args[0]] if step.args else xp.zeros_like(words)
        amount = xp.uint32(step.immediate)
        given = [values[arg] for arg in step.args]
        read = operands(step.op, given, xp.full_like(first, amount))
        if step.op is BitOp.SHR:
            value = first >> amount
        elif step.op is BitOp.ROTR:
            value = (first >> amount) | (first << xp.uint32(WORD - step.immediate))
        elif step.op is BitOp.SHL:
            value = first << amount
        elif step.op is BitOp.LOP3:
            value = (first if len(step.args) == 1 else first ^ values[step.args[1]]) & amount
        elif step.op is BitOp.LOGIC:
            value = _looked_up(step.table, read, xp)
        elif step.op is BitOp.IADD3:
            value = amount + sum((xp.uint32(0) - operand if step.table >> index & 1 else operand)
                                 for index, operand in enumerate(given))
        elif step.op is BitOp.IMAD:
            value = first * amount + (given[1] if len(given) > 1 else xp.uint32(0))
        elif step.op is BitOp.MINMAX:
            pair = read
            if step.table & 1:
                pair = [value.astype(xp.int32) for value in pair]
            value = (xp.maximum if step.table & 2 else xp.minimum)(*pair)
        elif step.op is BitOp.SAR:
            value = first.astype(xp.int32) >> xp.int32(step.immediate)
        elif step.op in (BitOp.SHRV, BitOp.SHLV):
            places = given[1]
            shifted = first >> xp.minimum(places, xp.uint32(WORD - 1)) if step.op is BitOp.SHRV \
                else first << xp.minimum(places, xp.uint32(WORD - 1))
            value = xp.where(places < xp.uint32(WORD), shifted, xp.uint32(0))
        elif step.op is BitOp.CMP:
            left, right = read
            if step.table & 8:
                left, right = left.astype(xp.int32), right.astype(xp.int32)
            compared = {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right,
                        "eq": left == right, "ne": left != right}[COMPARISONS[step.table & 7]]
            value = compared.astype(xp.uint32)
        elif step.op is BitOp.SEL:
            value = xp.where(first != xp.uint32(0), given[1], given[2])
        else:
            value = _permuted(given, step.immediate, xp)
        values.append(value.astype(xp.uint32))
    return tuple(values[index] for index in outputs)


def _looked_up[Words: (np.ndarray, jax.Array)](table: int, operands: Sequence[Words], xp) -> Words:
    """LOP3's `table` over its three `operands` (the first's truth table 0xF0, the second's 0xCC, the third's
    0xAA), as the sum of its minterms: each set bit of the table the AND of each operand or its complement."""
    a, b, c = operands
    value = xp.zeros_like(a)
    for minterm in range(8):
        if table >> minterm & 1:
            value |= ((a if minterm & 4 else ~a) & (b if minterm & 2 else ~b) & (c if minterm & 1 else ~c))
    return value


def _permuted[Words: (np.ndarray, jax.Array)](operands: Sequence[Words], selector: int, xp) -> Words:
    """PRMT's default mode over `operands` (the second the high word; the first again where it has one): each
    byte `k` of the result the byte that `selector`'s nibble `k` names of the eight (0-3 the first's)."""
    low, high = operands[0], operands[-1]
    value = xp.zeros_like(low)
    for k in range(4):
        source = selector >> 4 * k & 7
        word = low if source < 4 else high
        value |= (word >> xp.uint32(8 * (source % 4)) & xp.uint32(0xFF)) << xp.uint32(8 * k)
    return value


def _parities[Words: (np.ndarray, jax.Array)](words: Words, rows: Sequence[int], xp=np) -> Words:
    """Each of `words`, unsigned integers of `xp` (NumPy, or `jax.numpy` for a kernel's prepare step), mapped
    by `rows` (its bit `j` the parity of the word's bits in `rows[j]`): the one evaluation of an encoder."""
    word = words.dtype.type
    out = xp.zeros_like(words)
    for index, row in enumerate(rows):
        bit = xp.bitwise_count(words & word(row)).astype(words.dtype) & word(1)
        out |= bit << word(index)
    return out


@dataclasses.dataclass(frozen=True)
class BitForm:
    """A transform's instruction form: its `steps`, the value each output register is (`outputs`, 0 the stored
    word, `i + 1` step `i`'s), and the stored word's encoder (`encoder`: its bit `j` the parity of the input's
    bits in `encoder[j]`; the identity for a fixed layout)."""

    steps: tuple[BitStep, ...]
    outputs: tuple[int, ...]
    encoder: tuple[int, ...]

    def decoded(self, words: np.ndarray) -> tuple[np.ndarray, ...]:
        """Each output register of each stored word of `words` (`_run`'s, in NumPy), as uint64."""
        return tuple(value.astype(np.uint64)
                     for value in _run(self.steps, self.outputs, words.astype(np.uint32), np))

    @property
    def version(self) -> str:
        """Its stored layout's version: a digest of its encoder, which a packed checkpoint records beside its
        words and a load holds to the checked-in form's (algebra.md 7.4), so words stored in another layout
        are refused, never decoded by this form. Forms of one encoder share it, whatever their steps."""
        return hashlib.sha256(",".join(map(str, self.encoder)).encode()).hexdigest()[:16]

    def encoded(self, inputs: np.ndarray) -> np.ndarray:
        """The stored word of each of `inputs`, as uint64."""
        return _parities(inputs.astype(np.uint64), self.encoder)

    @property
    def issues(self) -> dict[Unit, int]:
        """Its instructions on each unit."""
        return {unit: sum(step.op.issues for step in self.steps if step.unit is unit) for unit in Unit}

    def work(self, words: float = 1) -> Work:
        """What decoding `words` stored words costs, in the one vocabulary every price is told in
        (`templates.cost.Work`, row 5386): each step's issues on its unit (`issues`), the ALU's as integer
        operations (`Work.integer_operations`) and the FMA pipe's as integer multiply-adds (IMAD, beside the
        fp32 lanes' FFMA at its own rate, `Work.integer_multiply_adds`); a step two output registers read
        counted once, as its PTX writes it once (`ptx_registers`)."""
        issues = self.issues
        return Work(integer_operations=issues[Unit.ALU] * words,
                    integer_multiply_adds=issues[Unit.FMA] * words)

    @property
    def live(self) -> int:
        """The most registers a word's decode holds at once: its stored word and each step's value, each
        from the step that makes it to the step that last reads it (whose result may take its register),
        an output register's to the decode's end: what a consumer prices beside its tiles before it admits
        one. `NVFP4_BFLOAT16_FORM` holds five."""
        end = len(self.steps) + 1
        last = {value: value for value in range(end)}
        for index, step in enumerate(self.steps, start=1):
            for arg in step.args:
                last[arg] = index
        for value in self.outputs:
            last[value] = end
        return max(sum(1 for value in range(at + 1) if last[value] > at or value == at) for at in range(end))

    @property
    def depth(self) -> int:
        """Its dependent instructions' longest chain. An instruction of no operand (a constant, `IADD3` of
        its immediate alone) starts one."""
        depths = [0]
        for step in self.steps:
            depths.append(1 + max((depths[arg] for arg in step.args), default=0))
        return max(depths[index] for index in self.outputs)

    def traced(self, words: jax.Array) -> tuple[jax.Array, ...]:
        """Each output register of each stored word of `words` (uint32), as JAX computes it (`_run`'s, in
        `jax.numpy`): a kernel's portable path and its interpreter's, where no inline assembly runs."""
        return _run(self.steps, self.outputs, words.astype(jnp.uint32), jnp)

    def values(self, words: jax.Array, dtype) -> jax.Array:
        """The `dtype` elements the registers of each stored word of `words` (uint32, `[..., c]`) hold
        (`traced`), register by register and each register's low bits first: `[..., c * n]`, `n` the
        registers' elements a word (a decode's elements in their natural order, `NVFP4_BFLOAT16_FORM`'s
        eight)."""
        registers = jnp.stack(self.traced(words), axis=-1)
        return jax.lax.bitcast_convert_type(registers, dtype).reshape(*words.shape[:-1], -1)

    def ptx_registers(self) -> str:
        """Every output register of the form as one PTX block over its stored word (`$N`, N its outputs'
        count) into `$0` to `$N-1`, each step it reads written once on the pipe its step names (`_PTX`): a
        kernel's inline assembly of several results (`inline_forms.registers`), so what it emits is the
        form's work (`work`)."""
        return self._block(self.outputs)

    def _block(self, outputs: Sequence[int]) -> str:
        """`outputs`' registers as one PTX block over the stored word (the operand after them) into `$0`
        on, each step they read written once."""
        word = f"${len(outputs)}"
        needed: set[int] = set()
        pending = list(outputs)
        while pending:
            value = pending.pop()
            if value and value not in needed:
                needed.add(value)
                pending.extend(self.steps[value - 1].args)
        names = {0: word, **{value: f"v{value}" for value in needed}}
        lines = [f".reg .b32 {', '.join(names[value] for value in sorted(needed))};"] if needed else []
        for value in sorted(needed):
            step = self.steps[value - 1]
            lines.append(_written(step, names[value], [names[arg] for arg in step.args]))
        lines += [f"mov.b32 ${at}, {names[output]};" for at, output in enumerate(outputs)]
        return "{\n" + "\n".join(lines) + "\n}"

    @property
    def price(self) -> tuple[int, int]:
        """A word's work's price (`work`, `priced`): a decoder's words are many and independent, so its
        pipes' throughput prices it, not its chain's latency."""
        return priced(self.work())


def priced(work: Work) -> tuple[int, int]:
    """A form's price from its work (`BitForm.work`): its busiest unit's issues, the ALU's integer operations
    or the FMA pipe's multiply-adds, then all its instructions (`Unit`: one rate), the order the search walks
    shapes in (`_priced`) and a form is chosen by."""
    alu, fma = work.integer_operations, work.integer_multiply_adds
    return int(max(alu, fma)), int(alu + fma)


# LOP3's truth table of `c & (a ^ b)` and of `c & a`, over its operands' tables 0xF0, 0xCC and 0xAA (PTX ISA,
# "Logic and Shift Instructions: lop3").
_MASKED_XOR, _MASKED = (0xF0 ^ 0xCC) & 0xAA, 0xF0 & 0xAA

_PTX = {
    (BitOp.SHR, Unit.ALU): lambda out, ins, amount: f"shr.b32 {out}, {ins[0]}, {amount};",
    # IMAD.HI.U32: the high word of a multiply by 2^(32-c) is the logical shift right by c.
    (BitOp.SHR, Unit.FMA): lambda out, ins, amount: f"mul.hi.u32 {out}, {ins[0]}, {1 << (WORD - amount):#x};",
    (BitOp.ROTR, Unit.ALU): lambda out, ins, amount: f"shf.r.wrap.b32 {out}, {ins[0]}, {ins[0]}, {amount};",
    (BitOp.SHL, Unit.ALU): lambda out, ins, amount: f"shl.b32 {out}, {ins[0]}, {amount};",
    # IMAD.SHL: a multiply by 2^k, the FMA pipe's left shift.
    (BitOp.SHL, Unit.FMA): lambda out, ins, amount: f"mul.lo.u32 {out}, {ins[0]}, {1 << amount:#x};",
    (BitOp.LOP3, Unit.ALU): lambda out, ins, mask: (
        f"lop3.b32 {out}, {ins[0]}, {ins[1]}, {mask:#010x}, {_MASKED_XOR:#04x};" if len(ins) == 2
        else f"lop3.b32 {out}, {ins[0]}, {ins[0]}, {mask:#010x}, {_MASKED:#04x};"),
}
"""Each linear instruction as the PTX written for its pipe (`_written` the others, which read a step's
table)."""


def _written(step: BitStep, out: str, ins: Sequence[str]) -> str:
    """Step `step` as PTX into `out` from `ins`: a linear one's `_PTX`; IADD3 as `add`/`sub` (ptxas issues one
    IADD3), IMAD as `mad.lo`, UMIN as `min.u32`, SHRV as `shr.b32` by a register (PTX clamps its amount at
    32), PRMT and LOGIC as themselves, the immediate their last operand."""
    imm = f"{step.immediate:#x}"
    if step.op.linear:
        return _PTX[step.op, step.unit](out, ins, step.immediate)
    if step.op is BitOp.LOGIC:
        return f"lop3.b32 {out}, {', '.join(operands(step.op, ins, imm))}, {step.table:#04x};"
    if step.op is BitOp.IADD3:
        lines = [f"mov.b32 {out}, {imm};"]
        lines += [f"{'sub' if step.table >> index & 1 else 'add'}.u32 {out}, {out}, {value};"
                  for index, value in enumerate(ins)]
        return " ".join(lines)
    if step.op is BitOp.IMAD:
        return f"mad.lo.u32 {out}, {ins[0]}, {imm}, {ins[1] if len(ins) > 1 else 0};"
    if step.op is BitOp.MINMAX:
        kind = f"{'max' if step.table & 2 else 'min'}.{'s32' if step.table & 1 else 'u32'}"
        return f"{kind} {out}, {', '.join(operands(step.op, ins, imm))};"
    if step.op is BitOp.SAR:
        return f"shr.s32 {out}, {ins[0]}, {step.immediate};"
    if step.op in (BitOp.SHRV, BitOp.SHLV):
        return f"{'shr' if step.op is BitOp.SHRV else 'shl'}.b32 {out}, {ins[0]}, {ins[1]};"
    if step.op is BitOp.CMP:
        kind = f"{COMPARISONS[step.table & 7]}.{'s32' if step.table & 8 else 'u32'}"
        left, right = operands(step.op, ins, imm)
        return (f"{{ .reg .pred p; setp.{kind} p, {left}, {right}; "
                f"selp.b32 {out}, 1, 0, p; }}")
    if step.op is BitOp.SEL:
        return f"{{ .reg .pred p; setp.ne.u32 p, {ins[0]}, 0; selp.b32 {out}, {ins[1]}, {ins[2]}, p; }}"
    return f"prmt.b32 {out}, {ins[0]}, {ins[-1]}, {imm};"
"""Each instruction as the PTX written for its pipe: a shift or rotation as `shr`/`shl`/`shf`, which ptxas
issues as SHF on the ALU, and a multiply by a power of two as `mul`, which it issues as IMAD on the FMA pipe
(PTX ISA, "Integer Arithmetic Instructions"; Nsight Compute's pipelines). PTX fixes the arithmetic, not the
SASS: ptxas chooses the final instructions, which the consumer's compile report shows."""


NVFP4_BFLOAT16_FORM = BitForm(
    steps=(BitStep(BitOp.ROTR, (0,), 6, Unit.ALU), BitStep(BitOp.SHL, (0,), 2, Unit.FMA),
           BitStep(BitOp.SHL, (0,), 6, Unit.FMA), BitStep(BitOp.SHL, (1,), 2, Unit.FMA),
           *(BitStep(BitOp.LOP3, args, 0x81C081C0, Unit.ALU) for args in ((0, 1), (0, 3), (0, 4), (2,)))),
    outputs=(5, 6, 7, 8),
    encoder=(0x4000100, 0x8000202, 0x4040401, 0x2800080, 0x1000000, 0x2000000, 0x4000000, 0x8000002,
             0x4040001, 0x20000808, 0x4010000, 0x8020002, 0x4000001, 0x8000000, 0x4040005, 0x20000008,
             0x40001000, 0x80002020, 0x40404010, 0x20080008, 0x10000000, 0x20000000, 0x40000000, 0x80000020,
             0x40400010, 0x2008080, 0x40100000, 0x80200020, 0x40000010, 0x80000000, 0x40400050, 0x2000080))
"""Eight E2M1 codes of a word in their natural order (code `i` at bits `4i` to `4i + 3`) decoded into four
registers of two bfloat16s, each the code's value times 2^-126: a rotation by 6 and left shifts by 2 and 6 and
of the rotation's by 2 (on the FMA pipe), four masked XORs (5 issues on the busiest pipe, 8 instructions). Its
encoder is the stored layout's version: weights stored in it decode by this form alone."""


E4M3_SCALE_FORM = BitForm(
    steps=(BitStep(BitOp.SHR, (0,), 3, Unit.ALU), BitStep(BitOp.SHL, (0,), 20, Unit.FMA),
           BitStep(BitOp.SHL, (1,), 27, Unit.FMA), BitStep(BitOp.LOP3, (2, 3), 0x87F00000, Unit.ALU)),
    outputs=(4,),
    encoder=(1, 2, 4, 8, 16, 32, 64, 128))
"""A block scale's E4M3 code (the low byte of a word) decoded into a float32 register, its fields where
float32's lie, the code's value times 2^-120: a right shift by 3, left shifts of the code by 20 and of that by
27 (on the FMA pipe), one masked XOR (2 issues on the busiest pipe, 4
instructions, 2 live registers); its encoder the identity, its layout fixed."""


def scales_decoded(codes: jax.Array) -> jax.Array:
    """Block scales' E4M3 codes (uint8 or uint32, a code each) as float32, exactly, by the declared
    transform (`E4M3_SCALE_FORM`, `traced`: a kernel's portable path; its PTX, `BitForm.ptx_registers`,
    where inline assembly runs) and the one restore rule (`float_bits.raised_exactly`, the register's owed
    2^120 from its bits: a subnormal scale as its mantissa's integer times 2^-9, never through a flushing
    lane). E4M3's two NaN codes, 0x7F and 0xFF, retain their sign with a quiet NaN payload, as the cast
    does. The linear fields alone would read them as 480 and -480 (row 3580)."""
    held = codes.astype(jnp.uint32)
    (pattern,) = E4M3_SCALE_FORM.traced(held)
    value = raised_exactly(jax.lax.bitcast_convert_type(pattern, jnp.float32), jnp.int32(120))
    return jnp.where(held & 0x7F == 0x7F, quiet_nan((held & np.uint32(0x80)) != 0, jnp.float32), value)


E8M0_SCALE_FORM = BitForm(
    steps=(BitStep(BitOp.LOP3, (0,), 0xFF, Unit.ALU),
           BitStep(BitOp.SHL, (1,), 23, Unit.FMA),
           BitStep(BitOp.IADD3, (1,), 1, Unit.ALU),
           BitStep(BitOp.LOP3, (3,), 0xFE, Unit.ALU),
           BitStep(BitOp.MINMAX, (4,), 1, Unit.ALU),
           BitStep(BitOp.SHL, (5,), 22, Unit.FMA),
           BitStep(BitOp.LOGIC, (2, 6), 0x00400000, Unit.ALU, 0xF2)),
    outputs=(7,),
    encoder=(1, 2, 4, 8, 16, 32, 64, 128))
"""Branchless 7-step E8M0 scale decode (price (5, 7): 5 ALU + 2 FMA, zero predicates) matching
the reference E8M0 decode on every byte: `0x00` -> `0x00400000` (`2^-127` subnormal),
`0xFF` -> `0x7FC00000` (NaN), and `1..254` -> `e << 23` (`2^(e-127)`), algebra.md §7.3, row 9040."""


def e8m0_decoded(codes: jax.Array) -> jax.Array:
    """Decode E8M0 scale bytes (`uint8` or `uint32`) to float32 via `E8M0_SCALE_FORM.traced`: normal powers
    `2^(e-127)` for `1..254`, subnormal `2^-127` for `0x00`, and NaN for `0xFF` (row 9040)."""
    (pattern,) = E8M0_SCALE_FORM.traced(codes.astype(jnp.uint32))
    return jax.lax.bitcast_convert_type(pattern, jnp.float32)


NVFP4_OWED = 2.0 ** 8
"""The factor an NVFP4 tile's decode (`nvfp4_decoded`) owes its values, which the epilogue's fp32 scale takes:
a prologue restores each code to float32 from the form's decode (`code 2^-126`, `NVFP4_BFLOAT16_FORM`,
`nvfp4_codes`), multiplies it by its block scale over 2^8 and narrows the product to bfloat16, exact and
within bfloat16's range, so the tile is the values over 2^8."""


def nvfp4_decoded(words: jax.Array, scales: jax.Array) -> jax.Array:
    """An NVFP4 tile in bfloat16, each value its E2M1 code times its block's E4M3 scale over `NVFP4_OWED`,
    exactly: `words` `[depth / 8, columns]` uint32, each the stored word of a column's eight consecutive
    codes along the depth in their own order, as `packed` packs them (a GEMM's staged words, whose
    depths are permuted, are read by `dew.nn.kernels.formats.NvFp4.decoded`), and `scales` `[depth / 16,
    columns]` float8_e4m3fn, one for each sixteen (`product.NVFP4.depth`, the format's one statement of
    its block); `[depth, columns]`: the code restored from its decode (`nvfp4_codes`) times its scale over
    2^8 in float32, exact (at most six significant bits) and within bfloat16's normal range, as a GPU's
    prologue forms it in one multiply per value (`NVFP4_OWED`), a GEMM operand prologue's per stage (the
    template's matrix-operand hook, algebra.md 7.4)."""
    codes = nvfp4_codes(words)
    owed = scales_decoded(jax.lax.bitcast_convert_type(scales, jnp.uint8)) * np.float32(1 / NVFP4_OWED)
    return (codes * jnp.repeat(owed, NVFP4.depth, axis=0)).astype(jnp.bfloat16)


def nvfp4_codes(words: jax.Array, dtype=jnp.float32) -> jax.Array:
    """The E2M1 codes of NVFP4's stored words (`words` `[depth / 8, columns]` uint32, each the stored word of
    a column's eight consecutive codes along the depth), `[depth, columns]` in `dtype` (float32 by default; a
    float64 truth's float64): the form's decode (`NVFP4_BFLOAT16_FORM`, each code times 2^-126 as a
    bfloat16) read as its lanes' bits and restored (`restored`). The portable decode's (`nvfp4_decoded`) and
    a truth's codes alike."""
    pattern = NVFP4_BFLOAT16_FORM.values(words.T, jnp.uint16).T.astype(jnp.uint32)
    return restored(pattern, dtype)


def restored(pattern: jax.Array, dtype=jnp.float32) -> jax.Array:
    """A bit-form's decoded value (`NVFP4_BFLOAT16_FORM`'s: each code times `2^-126` as a bfloat16) of each of
    `pattern` (uint32, a bfloat16's 16 bits in its low half), restored to the code in `dtype` (float32 by
    default; a float64 truth's float64) by the one restore rule (`float_bits.raised_exactly`, its bits moved
    to a float32's high half, the owed `2^126` from its bits: a code of 0.5 as its mantissa's integer times
    2^-7), formed in float32 and cast once (a narrower format holds neither its fraction field nor its power,
    row 8660; every finite code's restoring is a normal float32, which a wider one holds
    exactly). The one definition of the decoded value: the portable decode's (`nvfp4_decoded`), the native
    staged decode's, whatever lanes each extracts, and a truth's."""
    held = jax.lax.bitcast_convert_type(pattern << jnp.uint32(16), jnp.float32)
    restoring = raised_exactly(held, jnp.int32(126))
    return restoring.astype(dtype)


class Minifloat(NamedTuple):
    """A narrow float an encode rounds fp32 to (`encoded`): its exponent and mantissa bits, its bias, its
    largest finite code (the saturated one) and the code a NaN takes (None where it has none: e2m1, whose
    NaN saturates as the largest's)."""

    exponent: int
    mantissa: int
    bias: int
    largest: int
    nan: int | None

    @property
    def width(self) -> int:
        return 1 + self.exponent + self.mantissa

    @property
    def codes_per_word(self) -> int:
        """The codes a `WORD`-bit word holds (`packed`'s grouping, `fake_quant`'s held E4M3 codes')."""
        return WORD // self.width

    @property
    def largest_float32(self) -> int:
        """The largest finite code's value as fp32 bits: what a value past it saturates to."""
        exponent, fraction = self.largest >> self.mantissa, self.largest & ((1 << self.mantissa) - 1)
        return (exponent - self.bias + 127) << 23 | fraction << (23 - self.mantissa)


E4M3 = Minifloat(exponent=4, mantissa=3, bias=7, largest=0x7E, nan=0x7F)
"""FP8 e4m3fn: no infinity, its largest finite 448 (0x7E), NaN 0x7F."""

E5M2 = Minifloat(exponent=5, mantissa=2, bias=15, largest=0x7B, nan=0x7F)
"""FP8 e5m2: its largest finite 57344 (0x7B), NaN 0x7F as the saturating cvt keeps it."""

E2M1 = Minifloat(exponent=2, mantissa=1, bias=1, largest=0x7, nan=None)
"""FP4 e2m1 (NVFP4's code): its largest 6 (0x7), no NaN."""


def decoded(codes: jax.Array, minifloat: Minifloat) -> jax.Array:
    """`minifloat` codes (uint32 a code) as float32, exactly, by integer arithmetic: a normal code's exponent
    (rebiased to fp32's) and mantissa moved into an fp32 pattern, a subnormal code's mantissa times its
    place (2^(1 - bias - mantissa bits)), its sign kept, and non-finite codes mapped to +-inf or NaN from
    the format's own `nan`/`largest` fields (bitwise XLA's cast on every code, row 8549). No conversion
    instruction, which an older family lacks (an A100's ptxas refused the FP8 cvt, sm89's
    `cvt ... .e4m3x2`)."""
    word = jnp.uint32
    exponent = (codes >> word(minifloat.mantissa)) & word((1 << minifloat.exponent) - 1)
    mantissa = codes & word((1 << minifloat.mantissa) - 1)
    sign = (codes >> word(minifloat.exponent + minifloat.mantissa)) << word(31)
    raised = (exponent + word(127 - minifloat.bias)) << word(23)
    normal = jax.lax.bitcast_convert_type(sign | raised | (mantissa << word(23 - minifloat.mantissa)),
                                          jnp.float32)
    subnormal = mantissa.astype(jnp.float32) * jnp.float32(2.0 ** (1 - minifloat.bias - minifloat.mantissa))
    value = jnp.where(exponent == 0, jnp.where(sign != 0, -subnormal, subnormal), normal)
    if minifloat.nan is not None:
        magnitude = codes & word((1 << (minifloat.width - 1)) - 1)
        inf_code = ((1 << minifloat.exponent) - 1) << minifloat.mantissa
        if inf_code > minifloat.largest:
            inf = jax.lax.bitcast_convert_type(sign | word(0x7F800000), jnp.float32)
            value = jnp.where(magnitude == word(inf_code), inf, value)
        nan = magnitude > word(max(minifloat.largest, inf_code))
        value = jnp.where(nan, quiet_nan(sign != 0, jnp.float32), value)
    return value


def encoded[Words: (np.ndarray, jax.Array)](x: Words, minifloat: Minifloat, xp=jnp) -> Words:
    """fp32 `x` (as uint32 bits) rounded to `minifloat`'s codes, uint32 a code: to nearest, ties to even,
    saturating finite (an infinity, or a value past the largest, as the largest), a NaN as its NaN code
    (the largest's where it has none), as `cvt.rn.satfinite` gives it where a family has the instruction.
    Integer arithmetic alone (a family without the cvt, sm80's and sm86's, issues it so): the magnitude
    clipped to the largest as an unsigned minimum, then one rounding shift of the fp32 exponent and fraction
    for a normal result, of the significand with its implicit bit past the subnormal's place otherwise, its
    carry into the exponent the rounding's own."""
    word = xp.uint32
    sign = x >> word(31)
    magnitude = xp.minimum(x & word(0x7FFFFFFF), word(minifloat.largest_float32))
    nan = (x & word(0x7FFFFFFF)) > word(0x7F800000)
    biased = (magnitude >> word(23)).astype(xp.int32)
    exponent = biased - (127 - minifloat.bias)
    fraction = magnitude & word(0x7FFFFF)
    normal = exponent >= 1
    significand = xp.where(normal, word(0), (biased != 0).astype(word) << word(23)) | fraction
    value = xp.where(normal, exponent.astype(word) << word(23) | fraction, significand)
    beyond = xp.minimum(23 - minifloat.mantissa + 1 - exponent, 31)
    shift = xp.where(normal, 23 - minifloat.mantissa, beyond).astype(word)
    half = (word(1) << (shift - word(1))) - word(1)
    code = (value + half + (value >> shift & word(1))) >> shift
    nan_code = minifloat.largest if minifloat.nan is None else minifloat.nan
    code = xp.where(nan, word(nan_code), code)
    return code | sign << word(minifloat.width - 1)


def encode_form(minifloat: Minifloat) -> BitForm:
    """`encoded`'s instruction form for `minifloat`, a word to its code: the reference traced into the
    vocabulary and superoptimized at development time (each window of up to three steps replaced
    by a cheaper program of one or two that Z3 proves equal on every input), from 41 issues to 37 for each
    of e4m3, e5m2 and e2m1, the same program but for the minifloat's constants (its largest finite value,
    its bias, its mantissa's width, its NaN code and its sign's place). Proven against `encoded` on every
    fp32 word by its test; its PTX (`BitForm.ptx_registers`) a kernel's inline encode on a family with no
    satfinite cvt (sm80, sm86), where its consumer's timing decides it against the compiler's lowering of
    `encoded`."""
    m = minifloat.mantissa
    nan = minifloat.largest if minifloat.nan is None else minifloat.nan
    alu = Unit.ALU
    steps = (
        BitStep(BitOp.SHR, (0,), 31, alu),                                  # 1 the sign
        BitStep(BitOp.LOGIC, (0,), 0x7FFFFFFF, alu, 0xC0),                  # 2 the magnitude
        BitStep(BitOp.MINMAX, (2,), minifloat.largest_float32, alu),        # 3 saturated finite
        BitStep(BitOp.CMP, (2,), 0x7F800000, alu, 2),                       # 4 a NaN
        BitStep(BitOp.SHR, (3,), 23, alu),                                  # 5 its biased exponent
        BitStep(BitOp.IADD3, (5,), -(127 - minifloat.bias) & MASK, alu),    # 6 rebiased
        BitStep(BitOp.LOGIC, (3,), 0x7FFFFF, alu, 0xC0),                    # 7 its fraction
        BitStep(BitOp.CMP, (6,), 1, alu, 11),                               # 8 a normal result
        BitStep(BitOp.MINMAX, (5,), 1, alu),                                # 9 a normal input
        BitStep(BitOp.SHL, (9,), 23, alu),                                  # 10 its implicit bit
        BitStep(BitOp.LOGIC, (10, 7), 0, alu, 0xFC),                        # 11 its significand
        BitStep(BitOp.SEL, (8, 7, 11), 0, alu),
        BitStep(BitOp.SHL, (6,), 23, alu),
        BitStep(BitOp.LOGIC, (13, 7), 0, alu, 0xFC),
        BitStep(BitOp.SEL, (8, 14, 12), 0, alu),                            # 15 the value rounded
        BitStep(BitOp.IADD3, (6,), 24 - m, alu, 1),
        BitStep(BitOp.MINMAX, (16,), 31, alu, 1),
        BitStep(BitOp.IADD3, (), 23 - m, alu),
        BitStep(BitOp.SEL, (8, 18, 17), 0, alu),                            # 19 its shift
        BitStep(BitOp.IADD3, (19,), MASK, alu),
        BitStep(BitOp.IADD3, (), 1, alu),
        BitStep(BitOp.SHLV, (21, 20), 0, alu),
        BitStep(BitOp.IADD3, (22, 15), MASK, alu),                          # 23 plus half less one
        BitStep(BitOp.SHRV, (15, 19), 0, alu),
        BitStep(BitOp.LOGIC, (24,), 1, alu, 0xC0),                          # 25 the tie's bit
        BitStep(BitOp.IADD3, (23, 25), 0, alu),
        BitStep(BitOp.SHRV, (26, 19), 0, alu),                              # 27 the code
        BitStep(BitOp.IADD3, (), nan, alu),
        BitStep(BitOp.SEL, (4, 28, 27), 0, alu),
        BitStep(BitOp.SHL, (1,), minifloat.width - 1, alu),
        BitStep(BitOp.LOGIC, (29, 30), 0, alu, 0xFC),                       # 31 signed
    )
    return BitForm(steps, (len(steps),), tuple(1 << bit for bit in range(WORD)))

def packed[Words: (np.ndarray, jax.Array)](codes: Words, minifloat: Minifloat, xp=jnp) -> Words:
    """`codes` (unsigned, a code each, `[..., n]`) packed into uint32 words along the last axis, `[..., n *
    width / 32]`: e4m3's and e5m2's four a word little-endian (code 0 in the low byte, as `cvt ...x2` pairs
    and a bf16-ordered store give them), e2m1's eight as NVFP4's stored word (`NVFP4_BFLOAT16_FORM`'s encoder
    of the word holding code `i` at bits `4 i`), the word `nvfp4_decoded` reads. Each word its codes' shifts
    and ors, unrolled over its places: an elementwise fusion forms whole words a thread (row 14171), the one
    packing of codes into words (`fake_quant`'s held E4M3 codes too)."""
    per = minifloat.codes_per_word
    # Its words counted, not inferred: an empty leading axis infers none.
    grouped = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per)
    natural = functools.reduce(operator.or_, (grouped[..., place].astype(xp.uint32)
                                              << xp.uint32(minifloat.width * place) for place in range(per)))
    return _parities(natural, NVFP4_BFLOAT16_FORM.encoder, xp) if minifloat == E2M1 else natural


def nvfp4_tensor_scale(largest: jax.Array, quotient=None) -> jax.Array:
    """NVFP4's tensor scale of a tensor whose largest magnitude is `largest` (`nvfp4_coded`'s rule): it over
    6 * 448, at least fp32's least normal, 1 where it is zero, the quotient correctly rounded under every
    forms (`correctly_rounded_divide`: one scalar's division, free, and the reference's IEEE scale, which a
    backend's division by a constant, XLA's product with its rounded reciprocal, misses by an ulp) or
    `quotient`'s (a float64 truth's, `nvfp4_quotient`). A delayed-scaling recipe's scale of the largest
    magnitude its amax history holds (`dew.nn.kernels.projections.delayed_tensor_scale`, row 12721)."""
    quotient = correctly_rounded_divide if quotient is None else quotient
    least_normal = np.float32(np.finfo(np.float32).tiny)
    over = quotient(largest, np.float32(E2M1_MAX * E4M3_MAX))
    held, _, _, _ = raw_fields(largest)
    positive = (held != 0) & (held <= np.asarray(np.inf, largest.dtype).view(held.dtype))
    return jnp.where(positive, jnp.maximum(over, least_normal), np.float32(1))


def nvfp4_given_scale(tensor) -> jax.Array:
    """A tensor scale given in place of a tensor's own (a delayed-scaling recipe's, row 12721) as fp32: the
    one boundary every given scale passes (`nvfp4_coded`'s, an operand's stored one, a product epilogue's),
    refused unless one scalar, so no array of them quantizes each row at its own and scales each column by
    another's."""
    if jnp.ndim(tensor) != 0:
        raise ValueError(f"an NVFP4 tensor scale is one scalar, not a {jnp.shape(tensor)} array")
    return jnp.asarray(tensor, jnp.float32)


def nvfp4_own_scale(values: jax.Array, axes: tuple[str, ...] = ()) -> jax.Array:
    """`values`' own NVFP4 tensor scale, current scaling's: their largest peak's (`largest_peak`, a NaN
    masked, an infinity kept), correctly rounded at fp32 (`nvfp4_tensor_scale`'s), a float64 truth's at its
    own width. Inside a map splitting a tensor's rows over the manual `axes`, each device's `values` its
    share, the whole tensor's: the peak taken over every share (`jax.lax.pmax`). The one rule a quantization
    of them (`nvfp4_blocks`, `nvfp4_quantize`) and a recipe's map (`dew.nn.kernels.projections`) read."""
    wider = nvfp4_quotient(values.dtype) if values.dtype == jnp.float64 else None
    peak = largest_peak(None, values)
    return nvfp4_tensor_scale(jax.lax.pmax(peak, axes) if axes else peak, wider)


def nvfp4_quotient(dtype):
    """NVFP4's division of values of `dtype` to fp32, the one its XLA rule and its launch take
    (`dew.nn.kernels.nvfp4_quantize`): the backend's own `/` under the run's fast forms, as JAX's and
    Transformer Engine's quantizers divide; IEEE division's under the accurate forms
    (`precision.correctly_rounded_divide`, a launch's `div.rn.f32`), so the codes are the reference
    quantizer's bytes, a code whose quotient lies on an E2M1 midpoint among them; at a float64 truth's width,
    the float32 values' float64 quotient rounded once to fp32, each operand widened and the quotient narrowed
    on their bits (`widened_exactly`, `narrowed_float32`: a subnormal kept, which a flushing convert drops;
    row 14083), the same value (a quotient of 24-bit operands rounded to 53 bits, then to 24, rounds as
    once: 53 >= 2 x 24 + 2)."""
    from dew.nn.kernels.generation import numerics

    if dtype == jnp.float32:
        return correctly_rounded_divide if numerics().accurate else jnp.divide

    def quotient(numerator, denominator):
        # The float32 operand widened from its bits, which a flushing convert would zero (a subnormal scale).
        return narrowed_float32(jnp.asarray(numerator, dtype) / widened_exactly(denominator, dtype))
    return quotient


def nvfp4_coded(x: jax.Array, tensor: jax.Array | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """NVFP4 codes for a [depth, columns] matrix, its block scales and its tensor scale, resolving Explicit
    `unreduced` partial sums before scaling (row 18766)."""
    from dew.nn.sharding import sums_taken

    x = sums_taken(x)
    blocks = x.reshape(-1, NVFP4.depth, x.shape[-1])
    codes, scales, tensor = nvfp4_blocks(blocks, 1, tensor, encoded=True)
    return codes.reshape(x.shape), scales, tensor


def nvfp4_slices(blocks, tensor, slices: tuple[int, ...], *, encode: Callable, restore: Callable):
    """Encode each requested residual once, sharing the original tensor scale.
    The two storage layouts supply their code and scale representation. A
    repeated term reuses its bytes at each requested contraction position."""
    codes, scales, tensor = encode(blocks, tensor)
    terms = [(codes, scales)]
    for _ in range(max(slices, default=0)):
        value = restore(codes, scales)
        # The decoded block's six significant bits multiply either half
        # exactly, so contracting a multiply-add cannot change the next code.
        if blocks.dtype == jnp.float64:
            blocks = blocks - value * tensor
        else:
            word = jax.lax.bitcast_convert_type(tensor, jnp.uint32)
            shift = jnp.uint32((jnp.finfo(jnp.float32).nmant + 1) // 2)
            high = jax.lax.bitcast_convert_type((word >> shift) << shift, jnp.float32)
            blocks = (blocks - value * high) - value * (tensor - high)
        codes, scales, _ = encode(blocks, tensor)
        terms.append((codes, scales))
    return tuple(terms[i] for i in slices or (0,)), tensor


def nvfp4_blocks(blocks: jax.Array, axis: int, tensor: jax.Array | None, *, encoded: bool = False,
                 over: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
                 candidate: Callable[[jax.Array], jax.Array] | None = None):
    """Quantize each group of sixteen along `axis`, in source layout. The tensor scale
    divides once, rounded to fp32. Its block's scale is the least E4M3 value at or
    above that block's largest quotient over six. A supplied scale may saturate both.
    Two hooks a kernel tracing the rule supplies (a Pallas Triton launch's, which lowers
    no platform branch or barrier), None today's arithmetic: `over(blocks, tensor)`, the
    per-element quotient alone, the caller's division. The bytes are the rule's exactly
    only under IEEE fp32 division rounded to nearest with subnormals kept; a faster one
    (`div.full`) may move a code whose quotient lies within its error of an E2M1
    midpoint, and a block's scale by one E4M3 step where its peak lies within it of six
    times an E4M3 value; `candidate(x)`, the E4M3FN code of
    `x` that `fake_quant.fp8_codes`' CUDA arm gives (float8_e4m3fn), clipped to +-448 then
    rounded to nearest even. `_scale_ceiling` corrects a candidate one step low alone; a NaN never
    reaches it (the peak masks it), and an infinite peak clips to 448, never to NaN. Under the run's fast
    forms an fp32 block's codes and scales are Transformer Engine's instead (`nvfp4_fast`,
    `nvfp4_fast_scaled`), their codes `encoded`'s rounding of the scaled values."""
    quotient = nvfp4_quotient(blocks.dtype)
    tensor = nvfp4_own_scale(blocks) if tensor is None else nvfp4_given_scale(tensor)
    if nvfp4_fast(blocks.dtype):
        values, scales = nvfp4_fast_scaled(blocks, axis, nvfp4_encode_scale(tensor), candidate=candidate)
        codes = e2m1_codes(values)
        return (codes if encoded else decoded(codes, E2M1)), scales, tensor
    quotients = quotient(blocks, tensor) if over is None else over(blocks, tensor)
    # Keep subnormal maxima on flushing backends. A finite value yielding NaN does
    # not set a block peak (zero over zero beside a nonzero value, for example).
    word = jnp.uint32
    infinity = word(0x7F800000)
    magnitude = jax.lax.bitcast_convert_type(quotients, word) & word(0x7FFFFFFF)
    peak = jnp.max(jnp.where((magnitude > infinity) & jnp.isfinite(blocks), word(0), magnitude), axis=axis)
    # A negative or NaN tensor scale, or an all-zero block at scale zero, gets
    # a NaN block scale. Keep 0/0's positive NaN for the code of a mixed block.
    scale = jax.lax.bitcast_convert_type(tensor, word)
    invalid = (scale > infinity) | ((peak == 0) & (scale == 0))
    # Multiplication by RN(1/6) gives either neighbour on the much coarser E4M3
    # grid. Compare back in the numerator's units: six times an E4M3 value is
    # exact, and a step above it divides to at least 2/3 ulp above the boundary.
    # At zero, the first three subnormal words divided by six round to zero.
    largest = jax.lax.bitcast_convert_type(peak, jnp.float32)
    ratio = largest * np.float32(1 / E2M1_MAX)
    code = fp8_codes(ratio, stored=True) if candidate is None else candidate(ratio)
    limit = jax.lax.bitcast_convert_type(code.astype(jnp.float32) * E2M1_MAX, word)
    nearest = jax.lax.bitcast_convert_type(code, jnp.uint8).astype(word)
    rounded = _scale_ceiling(nearest, jnp.maximum(limit, word(3)), peak)
    stored = jnp.where(invalid, word(E4M3.nan), rounded).astype(jnp.uint8)
    scales = jax.lax.bitcast_convert_type(stored, jnp.float8_e4m3fn)
    each = jnp.expand_dims(scales.astype(jnp.float32), axis)
    positive = each > 0
    values = jnp.where(positive, jnp.where(magnitude > infinity, jnp.inf, quotients), 0)
    codes = e2m1_quotient(values, jnp.where(positive, each, 1), encoded=encoded)
    return codes, scales, tensor


def nvfp4_fast(dtype) -> bool:
    """Whether NVFP4's rule quantizes values of `dtype` as Transformer Engine's quantizer does
    (`nvfp4_fast_scaled`): fp32 ones under the run's fast forms (`generation.numerics`, the default), which
    pay no speed for accuracy past that reference's (BIBLE 6); the accurate forms', and a float64 truth's,
    the least E4M3 scale and the exact quotient's E2M1 rounding (`nvfp4_blocks`). JAX keys its traces on the
    run's numerics (`_cache.NUMERICS`), so no program traced under one forms is another's."""
    from dew.nn.kernels.generation import numerics

    return jnp.dtype(dtype) == jnp.float32 and not numerics().accurate


def nvfp4_encode_scale(tensor: jax.Array) -> jax.Array:
    """NVFP4's encode scale at the fp32 `tensor` scale (Transformer Engine's `S_enc`, `nvfp4_fast_scaled`'s):
    its IEEE reciprocal, which a launch's caller takes in XLA and hands its program (`nvfp4_quantize`)."""
    return correctly_rounded_divide(np.float32(1), tensor)


def nvfp4_fast_scaled(blocks: jax.Array, axis: int, encode: jax.Array,
                      candidate: Callable[[jax.Array], jax.Array] | None = None
                      ) -> tuple[jax.Array, jax.Array]:
    """Transformer Engine's NVFP4 quantization of fp32 `blocks` (each sixteen along `axis`) at the `encode`
    scale (`nvfp4_encode_scale`), short of its codes' rounding: the values its E2M1 conversion rounds
    (`e2m1_codes`; PTX's `cvt.rn.satfinite.e2m1x2.f32` in a launch) and each block's E4M3 scale, by
    `nvfp4_fast_block`'s arithmetic on each block's largest magnitude (by its words: a NaN's past every finite
    one), its E4M3 conversion `candidate` (as `nvfp4_blocks`', or `fake_quant.fp8_codes`). A block of no
    positive scale holds zeros."""
    word = jnp.uint32
    magnitude = jax.lax.bitcast_convert_type(blocks, word) & word(0x7FFFFFFF)

    def converted(ratio):
        code = fp8_codes(ratio, stored=True) if candidate is None else candidate(ratio)
        return jax.lax.bitcast_convert_type(code, jnp.uint8).astype(word)

    codes, positive, inverse = nvfp4_fast_block(jnp.max(magnitude, axis=axis), encode, convert=converted,
                                                decode=_e4m3_values)
    positive, inverse = (jnp.expand_dims(each, axis) for each in (positive, inverse))
    values = jnp.where(positive, blocks * inverse, np.float32(0))
    return values, jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e4m3fn)


def nvfp4_fast_block(peak: jax.Array, encode: jax.Array, *, convert: Callable[[jax.Array], jax.Array],
                     decode: Callable[[jax.Array], jax.Array] = scales_decoded,
                     divide: Callable[[jax.Array, jax.Array], jax.Array] = correctly_rounded_divide
                     ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Transformer Engine's NVFP4 arithmetic for a block of largest magnitude `peak` (its word, uint32) at
    the `encode` scale (`nvfp4_encode_scale`): its E4M3 scale's code (uint32), whether that scale is
    positive, and the multiplier its values take; the one rule `nvfp4_fast_scaled` and a GEMM epilogue's
    quantize take (`quantized._nvfp4_quantize_epilogue`), each with its backend's own operations, every one
    correctly rounded, so their bytes are one another's: `convert(ratio)`, the E4M3 code of an fp32 ratio
    rounded to nearest, saturating at 448; `decode(code)`, the code's value; `divide`, IEEE division. The
    encode scale is held at fp32's largest finite value (a subnormal or zero tensor scale's), so a block's
    zeros stay zeros; its scale is its peak times that over six; its multiplier that over its scale. A NaN
    peak, a NaN or negative tensor scale, or a zero peak at an encode scale past fp32's, takes a NaN scale
    (`nvfp4_blocks`'), whatever `convert` makes of the ratio."""
    word = jnp.uint32
    infinity = word(0x7F800000)
    stated = jax.lax.bitcast_convert_type(encode, word)
    invalid = (stated > infinity) | (peak > infinity) | ((peak == 0) & (stated == infinity))
    held = jnp.minimum(encode, np.float32(np.finfo(np.float32).max))
    ratio = jax.lax.bitcast_convert_type(peak, jnp.float32) * (held * np.float32(1 / E2M1_MAX))
    codes = jnp.where(invalid, word(E4M3.nan), convert(ratio))
    each = decode(codes)
    positive = each > 0
    return codes, positive, divide(held, jnp.where(positive, each, np.float32(1)))


def _e4m3_values(codes: jax.Array) -> jax.Array:
    """E4M3 `codes` (uint32 a code) as fp32, by the cast."""
    return jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e4m3fn).astype(jnp.float32)


def e2m1_codes(values: jax.Array) -> jax.Array:
    """fp32 `values`' E2M1 codes (uint32 a code, its sign bit 3): rounded to nearest, ties to even, saturating
    finite at 6, as PTX's `cvt.rn.satfinite.e2m1x2.f32` gives them a pair (`encoded`'s integer rounding)."""
    return encoded(jax.lax.bitcast_convert_type(values, jnp.uint32), E2M1)


def scales_rounded_up(nearest: jax.Array, ratio: jax.Array) -> jax.Array:
    """The least E4M3 code covering a kernel's already rounded fp32 ratio."""
    return _scale_ceiling(nearest, jax.lax.bitcast_convert_type(scales_decoded(nearest), jnp.uint32),
                          jax.lax.bitcast_convert_type(ratio, jnp.uint32))


def _scale_ceiling(nearest, limit, target):
    """Step up by unsigned magnitude, preserving subnormal targets and saturating at 448."""
    word = jnp.uint32
    rounded = jnp.where(limit < target, jnp.minimum(nearest + word(1), word(E4M3.largest)), nearest)
    return jnp.where(target > word(0x7F800000), word(E4M3.nan), rounded)
