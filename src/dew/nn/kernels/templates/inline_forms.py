"""A bit form's decode emitted inline (docs/design/algebra.md §7.4): each output register of a `bits.BitForm`
over a register tile of stored words, one PTX block a word (`BitForm.ptx`), through Mosaic GPU's inline
assembly (`plgpu.inline_mgpu`, LLVM's `inline_asm` on each 32-bit word of each register), so the decoder is
the form's own instructions on the pipes its steps name rather than XLA's lowering of their `jax.numpy`
reading (`BitForm.traced`, which an interpreter runs, where no inline assembly does); and a register tile's
IEEE fp32 quotients the same way (`quotients`: PTX's `div.rn.f32`), and its 4-bit codes two a byte
(`paired`: PTX's `bfi.b32`); and a register tile's alternate column groups apart (`split_groups`), its
registers read where they lie, no instruction; and an fp32 register tile rounded to bf16 saturating, a pair
an instruction (`satfinite_bf16`: PTX's `cvt.rn.satfinite.bf16x2.f32`)."""


import dataclasses
import functools
from collections.abc import Callable

import numpy as np
from jax import numpy as jnp
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir as mgpu_ir
from jax.extend.mlir.dialects import arith as mgpu_arith, vector as mgpu_vector
from jaxlib.mlir.dialects import llvm as mgpu_llvm

from dew.nn.kernels import bits


@dataclasses.dataclass(frozen=True)
class RegisterForm:
    """An inline body of this module's (`plgpu.inline_mgpu`'s): `body(ctx, *tiles)` on its operands' registers
    alone, each lane's own in and out, no barrier, wait or memory access, which a reader of a kernel's
    synchronization (the ring protocol's checker) skips by its type. `inline_work.body_work` holds a body's
    count while its form lives (row 12991), so a body every call shares has one form every call shares (a
    module's, a cached body's). Its body a function of this module's, whatever it takes besides its tiles
    `given` by name, plain values: equal calls' forms equal, one count among them, rather than a fresh
    closure's each, and its kernel's lowering keyed by them (`kept_lowerings._inline_key`)."""

    body: Callable
    given: tuple[tuple[str, int | str], ...] = ()

    def __call__(self, ctx, *tiles):
        return self.body(ctx, *tiles, **dict(self.given))


def _inlined(form: RegisterForm, arg_types: tuple, return_type: tuple) -> Callable:
    """`form` inlined over operands of `arg_types` (`plgpu.inline_mgpu`)."""
    return plgpu.inline_mgpu(arg_types=arg_types, return_type=return_type)(form)


def registers(form: bits.BitForm, words, layout) -> tuple:
    """Each output register of `form` over `words` (uint32, a register tile in `layout`), as `form.traced`
    gives them, each a uint32 tile in `layout`: one PTX block a word computing every register
    (`BitForm.ptx_registers`), each step once, which a kernel's emission counts as emitted
    (`inline_work.body_work`)."""
    typed = plgpu.ShapeDtypeStruct(words.shape, jnp.dtype(jnp.uint32), layout=layout)
    decoded = RegisterForm(_decoded, (("ptx", form.ptx_registers()), ("outputs", len(form.outputs))))
    return _inlined(decoded, (layout,), (typed,) * len(form.outputs))(words)


def _decoded(ctx, words, *, ptx: str, outputs: int) -> tuple:
    """`registers`' inline body: `ptx` on each word, its `outputs` registers."""
    del ctx
    return _asm((words,), ptx, outputs)


def quotients(numerator, denominator, layout):
    """`numerator / denominator` (each an fp32 register tile in `layout`, of one shape, or a Python number,
    the instruction's immediate: a scale's reciprocal `1 / s`) as IEEE fp32 division rounds it, subnormals
    kept: PTX's `div.rn.f32` an element, the correctly rounded quotient
    (`precision.correctly_rounded_divide`'s), where its software form issued dozens of instructions an element
    and spilled a quantizing epilogue on tcgen05 (row 12721); a kernel's emission counts it as emitted
    (`inline_work.body_work`). A constant's tile is no operand: Mosaic GPU casts no splat to a register layout
    for an inline body (witness/b1-probe-6, sm100)."""
    tiles = [value for value in (numerator, denominator) if not isinstance(value, (int, float))]
    placed = iter(range(1, len(tiles) + 1))
    numerator_at, divisor_at = (_immediate(value) if isinstance(value, (int, float)) else f"${next(placed)}"
                                for value in (numerator, denominator))
    typed = plgpu.ShapeDtypeStruct(tiles[0].shape, jnp.dtype(jnp.float32), layout=layout)
    form = RegisterForm(_divided, (("numerator", numerator_at), ("divisor", divisor_at)))
    return _inlined(form, (layout,) * len(tiles), (typed,))(*tiles)[0]


def _immediate(value: float) -> str:
    """`value` as an fp32 immediate PTX states by its bits."""
    return f"0f{int(np.float32(value).view(np.uint32)):08X}"


def _divided(ctx, *tiles, numerator: str, divisor: str) -> tuple:
    """`quotients`' inline body: `numerator` over `divisor`, each an immediate or a tile's operand (`$k`)."""
    del ctx
    return _asm(tiles, f"div.rn.f32 $0, {numerator}, {divisor};", 1, kind="f")


def paired(codes, layout):
    """Each two adjacent columns' 4-bit codes of `codes` (a uint8 tile of codes below 16 in `layout`, whose
    registers hold column pairs: WGMMA's and tcgen05's) one byte, the even column's in its low nibble, as a
    sub-byte array packs them (XLA's float4): `[rows, columns / 2]` uint8 in the layout halved along its
    columns (`halved`), each byte in the thread that held its pair, one PTX bit-field insert a byte (row
    12743). Mosaic GPU takes no strided slice of a register tile (witness/packing-1), so the pairs are read
    in the registers that hold them."""
    packed = halved(layout)
    rows, columns = codes.shape
    typed = plgpu.ShapeDtypeStruct((rows, columns // 2), jnp.dtype(jnp.uint8), layout=packed)

    def pairs(ctx, codes):
        del ctx
        i8, i32 = mgpu_ir.IntegerType.get_signless(8), mgpu_ir.IntegerType.get_signless(32)
        byte = mgpu_ir.VectorType.get([1], i8)
        out = np.empty_like(codes.registers)
        for index, register in np.ndenumerate(codes.registers):
            low, high = (mgpu_arith.extui(i32, mgpu_vector.extract(
                register, dynamic_position=[], static_position=mgpu_ir.DenseI64ArrayAttr.get([at])))
                for at in (0, 1))
            # The odd column's code into bits 4 to 7 of the even column's.
            both = mgpu_llvm.inline_asm(i32, [low, high], "bfi.b32 $0, $2, $1, 4, 4;", "=r,r,r")
            out[index] = mgpu_vector.from_elements(byte, [mgpu_arith.trunci(i8, both)])
        return (mgpu_fragments.FragmentedArray(_registers=out, _layout=packed.to_mgpu(), _is_signed=False),)

    return _inlined(RegisterForm(pairs), (layout,), (typed,))(codes)[0]


def split_groups(tile, group: int, layout, ways: int = 2) -> tuple:
    """`tile` (`[rows, columns]` in `layout`) as its `ways` interleaved runs of `group` columns (the first,
    the second, ... `ways` apart), each `[rows, columns / ways]` in `layout`: the registers holding each run
    selected where they lie, no instruction (a wide gated product's gate and up columns, a hyper-connection
    read's streams, `templates.gemm.wide`). A run is whole tiles of the layout's outermost column tile
    (WGMMA's and TCGEN05's 8, mma.sync's 8 a warp along the columns), each thread holding the same columns
    of every run, so the tiles share the layout."""
    tiled = layout.to_mgpu()
    atom = tiled.tiling.tiles[0][-1]
    rows, columns = tile.shape
    if group % atom or columns % (ways * group):
        raise ValueError(f"{columns} columns in {layout}'s {atom}-column tiles hold no whole {ways}-way runs "
                         f"of {group} columns")
    typed = plgpu.ShapeDtypeStruct((rows, columns // ways), jnp.dtype(tile.dtype), layout=layout)
    split = _split_runs(group // atom, ways)
    return tuple(_inlined(split, (layout,), (typed,) * ways)(tile))


@functools.cache
def _split_runs(per: int, ways: int = 2) -> RegisterForm:
    """The inline form splitting a tile's registers into its `ways` interleaved runs of `per` of its layout's
    column tiles (`split_groups`), one form a `per` and `ways`: `inline_work.body_work` holds a body's count
    by its form, so equal calls reuse it (row 12991)."""
    return RegisterForm(_split, (("per", per), ("ways", ways)))


def _split(ctx, tile, *, per: int, ways: int) -> tuple:
    """`_split_runs`' inline body."""
    del ctx
    runs = np.arange(tile.registers.shape[1]).reshape(-1, ways, per)
    return tuple(mgpu_fragments.FragmentedArray(_registers=tile.registers[:, runs[:, way].ravel()],
                                                _layout=tile.layout, _is_signed=tile.is_signed)
                 for way in range(ways))


def satfinite_bf16(value, layout):
    """`value` (an fp32 register tile in `layout`, whose registers hold whole pairs: mma.sync's, WGMMA's,
    tcgen05's) rounded to bf16, saturating at bf16's largest finite value, a NaN a NaN: `jnp.clip(value,
    -BF16_LARGEST, BF16_LARGEST).astype(jnp.bfloat16)` bit for bit, as PTX's `cvt.rn.satfinite.bf16x2.f32`
    a pair (sm_80 on, PTX ISA 8.1) rounds and then saturates, BF16_LARGEST itself a bf16. The clip lowered
    to two clamps an element (`max.NaN`, `min.NaN`) before the pair's conversion: a large share of Kimi
    delta attention's intra walk's issues a step, its staged parts' (`product.bf16_parts`)."""
    typed = plgpu.ShapeDtypeStruct(value.shape, jnp.dtype(jnp.bfloat16), layout=layout)
    return _inlined(_SATFINITE_BF16, (layout,), (typed,))(value)[0]


def _satfinite_bf16(ctx, tile):
    """`satfinite_bf16`'s inline body (`_SATFINITE_BF16`)."""
    del ctx
    i32 = mgpu_ir.IntegerType.get_signless(32)
    out = np.empty_like(tile.registers)
    for index, register in np.ndenumerate(tile.registers):
        [count] = mgpu_ir.VectorType(register.type).shape
        if count % 2:
            raise ValueError(f"{tile.layout}'s registers hold {count} elements, no whole pairs")
        words = []
        for at in range(0, count, 2):
            low, high = (mgpu_vector.extract(register, dynamic_position=[],
                                             static_position=mgpu_ir.DenseI64ArrayAttr.get([at + i]))
                         for i in (0, 1))
            # The pair's later element in the word's upper half, `cvt`'s first operand.
            words.append(mgpu_llvm.inline_asm(i32, [high, low], "cvt.rn.satfinite.bf16x2.f32 $0, $1, $2;",
                                              "=r,f,f"))
        packed = mgpu_vector.from_elements(mgpu_ir.VectorType.get([count // 2], i32), words)
        out[index] = mgpu_vector.bitcast(mgpu_ir.VectorType.get([count], mgpu_ir.BF16Type.get()), packed)
    return (mgpu_fragments.FragmentedArray(_registers=out, _layout=tile.layout, _is_signed=None),)


_SATFINITE_BF16 = RegisterForm(_satfinite_bf16)
"""`satfinite_bf16`'s inline form, one for every call (`RegisterForm`)."""


def _tf32_product(ctx, acc, left, right):
    """`acc + left @ right`, fp32's operands as TF32 by one mma.sync (`mosaic_sm80.MmaIssuer._mma`): `2 m n k`
    TF32 FLOPs, its accumulator `[m, n]` and its left operand `[m, k]`, a warp's registers alone."""
    del ctx
    return mgpu.mma(acc, left, right)


TF32_PRODUCT = RegisterForm(_tf32_product)
"""`_tf32_product`'s inline form, one for every call (`RegisterForm`)."""


def halved(layout):
    """`layout` (a register layout whose vectors are two adjacent columns, its tiling's last tile `(2,)`)
    with each tile's columns halved and a vector of one: the layout of a tile of each pair's one value, held
    by the thread that held the pair (`paired`)."""
    tiled = layout.to_mgpu()
    *tiles, vector = tiled.tiling.tiles
    if vector != (2,) or any(tile[-1] % 2 for tile in tiles):
        raise ValueError(f"{layout}'s registers hold no column pairs to halve")
    narrow = tuple((*tile[:-1], tile[-1] // 2) for tile in tiles)
    return plgpu.Layout.TILED(mgpu_fragments.Tiling((*narrow, (1,))), warp_dims=tiled.warp_dims,
                              lane_dims=tiled.lane_dims, vector_dim=tiled.vector_dim)


def _asm(arrays: tuple, ptx: str, registers_out: int, *, kind: str = "r") -> tuple:
    """`ptx` (`registers_out` 32-bit registers of one 32-bit element of each of `arrays`, of one shape and
    layout; constraints `=k,...,k`, `k` its `kind`, `r` an integer word's and `f` an fp32's) on each element
    of `arrays`' registers, an element a block: each output register's array."""
    element, name = ((mgpu_ir.IntegerType.get_signless(32), "i32") if kind == "r"
                     else (mgpu_ir.F32Type.get(), "f32"))
    # One output register is its block's value, several a struct of them (as Mosaic GPU's `inline_ptx`
    # returns them): LLVM refuses a struct of one output.
    returned = (element if registers_out == 1
                else mgpu_ir.Type.parse(f"!llvm.struct<({', '.join([name] * registers_out)})>"))
    constraints = ",".join([f"={kind}"] * registers_out + [kind] * len(arrays))
    first = arrays[0]
    outs = [np.empty_like(first.registers) for _ in range(registers_out)]
    for index, register in np.ndenumerate(first.registers):
        [count] = mgpu_ir.VectorType(register.type).shape
        decoded = [mgpu_llvm.mlir_undef(register.type) for _ in range(registers_out)]
        for at in range(count):
            position = mgpu_ir.DenseI64ArrayAttr.get([at])
            taken = [mgpu_vector.extract(array.registers[index], dynamic_position=[],
                                         static_position=position) for array in arrays]
            done = mgpu_llvm.inline_asm(returned, taken, ptx, constraints)
            for output in range(registers_out):
                value = done if registers_out == 1 else mgpu_llvm.extractvalue(element, done, [output])
                decoded[output] = mgpu_vector.insert(value, decoded[output], dynamic_position=[],
                                                     static_position=position)
        for output in range(registers_out):
            outs[output][index] = decoded[output]
    return tuple(mgpu_fragments.FragmentedArray(_registers=out, _layout=first.layout,
                                                _is_signed=False if kind == "r" else None)
                 for out in outs)
