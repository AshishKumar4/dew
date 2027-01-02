"""The low-precision operand formats the GEMM template multiplies (row 3621, 4519): an NVFP4 matrix as Dew
stores it (`NvFp4`, its E2M1 codes in OCP's natural order Rime's GEMM reads, its block and tensor scales), an
MXFP8 operand (`MxFp8`, E4M3 codes under E8M0 scales every 32 of its depth) and an NVFP4 operand of the
block-scaled products (`NvFp4Block`): their codecs and values alone. Their products and selectors are the
GEMM's (`gemm`), their recipes' projections a layer's (`projections`)."""

import dataclasses
import functools
import hashlib
import math
from collections.abc import Callable, Sequence
from typing import ClassVar, Literal, NamedTuple, Self, overload

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.typing import DTypeLike

from dew.nn.float_bits import exact_power2, largest_magnitude, owed_product, quiet_nan, raw_fields
from dew.nn.kernels import bits, generation, product as formats_of
from dew.nn.precision import at_least_fp32, rounded_operand
from dew.nn.sharding import placed_alike, whole_first

NVFP4_STAGE = 256
"""The depths an `NvFp4`'s words and scales are held to whole multiples of: each column's block scales a
16-byte row (a copy's least)."""

TERNARY_GROUP = 256
"""Dew: the depths a BitNet b1.58 ternary weight matrix's staged order groups (`ternary_staged_depth`,
row 1464): sixteen uint32 words a column (a 64-byte row), each word's sixteen 2-bit codes decoding into
sixteen-depth slices."""

@dataclasses.dataclass(frozen=True)
class WindowLayout:
    """Dew: the one layout of a lossless bfloat16 window matrix (`formats.Bf16Window`, row 5387) its encoder,
    its decoders (the XLA one, a stage's lanes), its stream, its price and its form digest read (row 13707).
    Its coding is fixed: a weight's byte (its sign and 7 mantissa bits, or an escape's index) and 4-bit
    offset, packed into uint32 words a stage streams in blocks of sixteen, so a group (one nibble block's
    depths) holds two byte blocks of 64 depths and a window of 15 binades, and its escapes two 16-bit values
    a meta word, low half first. Its meta's placement is its choice: `meta_words` words a group, its base at
    `base_word`, its escapes at `escape_words` (`window_bits` takes the two words), the rest zero. Every
    field is the stored form's (`fingerprint`): the depths a stage decodes are the kernel's schedule."""
    meta_words: int = 4
    base_word: int = 0
    escape_words: tuple[int, ...] = (1, 2)

    def __post_init__(self):
        placed = (self.base_word, *self.escape_words)
        if (len(self.escape_words) != 2 or len(set(placed)) != len(placed)
                or not all(0 <= word < self.meta_words for word in placed)):
            raise ValueError(f"a window's meta places its base and its four escapes on distinct words of its "
                             f"{self.meta_words}, not {placed}")

    block_words = 16
    """The uint32 words a block holds a column (a 64-byte row, a stage copy's): each `block_words`-deep slice
    of a block one code of each word (`byte_depth`, `nibble_depth`, `unpacked`)."""
    group = block_words * 8
    """The depths a group shares a base and escapes over: a nibble block's (its words' 8 offsets each)."""
    byte_block = block_words * 4
    """The depths a byte block holds: its words' 4 bytes each."""
    binades = 2 ** 4 - 1
    """The binades a group's 4-bit offsets code (offsets 1 to 15, offset 0 a signed zero or an escape)."""

    @property
    def byte_blocks(self) -> int:
        """The byte blocks a group holds."""
        return self.group // self.byte_block

    @property
    def escapes(self) -> int:
        """The exact values below its window a group holds, two a meta word."""
        return 2 * len(self.escape_words)

    @property
    def byte_words(self) -> int:
        """The uint32 words a group's bytes hold a column."""
        return self.block_words * self.byte_blocks

    @property
    def words(self) -> int:
        """The uint32 words a group holds a column: its bytes' then its nibbles' (one block)."""
        return self.byte_words + self.block_words

    def byte_depth(self, group, word, code):
        """The depth the byte plane gives word `word`'s byte `code` (`0..3`) of its `byte_block`-deep
        `group`: each byte's sixteen-depth slice holds the group's words in order, as a stage decode reads
        them a lane at a time (`ternary_staged_depth`'s order)."""
        return self.byte_block * group + self.block_words * code + word

    def nibble_depth(self, group, word, code):
        """The depth the nibble plane gives word `word`'s nibble `code` (`0..7`) of its `group`."""
        return self.group * group + self.block_words * code + word

    def unpacked(self, words: jax.Array, bits: int) -> jax.Array:
        """A plane's codes in their depths' order (`byte_depth`'s or `nibble_depth`'s inverse) from its
        words (`[..., blocks * block_words]` uint32, `32 // bits` codes of `bits` bits a word): a block's
        word `w` holds its code `c` at depth `block_words * c + w` of the block, so each code's shift of a
        block's words is its next `block_words` depths, by shifts and reshapes alone (no gather by the
        staged order, `formats.window_byte_rows`)."""
        *lead, count = words.shape
        blocks, codes = count // self.block_words, 32 // bits
        shifts = (bits * jnp.arange(codes, dtype=jnp.uint32))[:, None]
        held = (words.reshape(*lead, blocks, 1, self.block_words) >> shifts) & ((1 << bits) - 1)
        return held.reshape(*lead, blocks * codes * self.block_words)

    def fingerprint(self) -> bytes:
        """The stored form's fields as bytes, which the form digest folds in (`formats.window_form_version`):
        its meta's placement (an encoding of another reads as another's)."""
        stored = (self.group, self.byte_block, self.meta_words, self.base_word, self.escape_words)
        return repr(stored).encode()


WINDOW = WindowLayout()
"""Dew: the bfloat16 window's layout (`WindowLayout`)."""


def ternary_staged_depth(group, word, code):
    """Dew: the depth `formats.ternary_staged_rows` gives word `word`'s 2-bit `code` (`0..15`) of `group`."""
    return TERNARY_GROUP * group + 16 * code + word


def _staged_rows(depth: int, group: int, code_width: int, depth_fn, label: str) -> np.ndarray:
    """Shared staged-depth permutation for packed weight matrices (`ternary_staged_rows`)."""
    if depth % group:
        raise ValueError(f"a {label} matrix's depth is whole {group}-deep groups, not {depth}")
    groups, within = np.divmod(np.arange(depth), group)
    word, code = np.divmod(within, 32 // code_width)
    return depth_fn(groups, word, code)


def form_version(encoder: str, order: np.ndarray) -> bytes:
    """The 8-byte digest of a packed encoding: its words' `encoder`, a hex name of how a word holds its
    codes, and the depth `order` its codes lie in. Changing either invalidates stored words."""
    return hashlib.sha256(bytes.fromhex(encoder) + np.asarray(order, "<i4").tobytes()).digest()[:8]


FORM = form_version(hashlib.sha256(b"dew:nvfp4:natural-nibbles").hexdigest()[:16], np.arange(NVFP4_STAGE))
"""The version of the form an `NvFp4`'s words are packed by (`form_version`: OCP's natural nibble order and
its depths in their own order), as the bytes a matrix states beside its words (`NvFp4.form`): words packed
by another form decode wrong by this one, so a load refuses them and asks for them repacked from the source
weights (`NvFp4.checked`; rows 6101, 8662), but an earlier Dew's staged one (`STAGED_FORM`), whose words a
restore repacks (`restored`)."""

STAGED_GROUP = formats_of.NVFP4.depth * bits.E2M1.codes_per_word
"""The depths an earlier Dew's staged NVFP4 order grouped (`staged_depth`): a block's depth of word rows
(sixteen), decoded code by code (eight a word) into as many block-deep slices, 128."""


def staged_depth(group, word, code):
    """The depth an earlier Dew's staged order gave word `word`'s code `code` of group `group`: each code's
    sixteen-depth slice (an NVFP4 block's) held the group's words in order, as its mainloop decoded them."""
    return STAGED_GROUP * group + formats_of.NVFP4.depth * code + word


STAGED_FORM = bytes.fromhex("74c8719c0677ae08")
"""The form an earlier Dew packed an `NvFp4`'s words by, before OCP's natural order (`FORM`), as its
checkpoints hold it: each word an invertible linear re-encoding of its eight codes (`_staged_codes` reads
it), in the staged depth order (`staged_depth`). A checkpoint of it restores, its words repacked in natural
order (`natural_words`), each code its own."""


def natural_words(words: jax.Array | np.ndarray) -> jax.Array:
    """An `NvFp4`'s words packed by `STAGED_FORM` (`[..., width, depth / 8]`) packed again in OCP's natural
    order (`FORM`): each code read where its staged order put it (`_staged_codes`, its depth's by `_unstaged`)
    and packed at its own depth (`bits.packed`), every code the same; its block scales lie in the depths' own
    order under either form."""
    decode = functools.partial(_unstaged, codes_of=_staged_codes, group=STAGED_GROUP,
                               code_width=bits.E2M1.width, depth_fn=staged_depth, label="NVFP4")
    # Each matrix's own, over every leading axis: a bank's groups, a stack of banks' layers before them.
    for _ in range(jnp.ndim(words) - 2):
        decode = jax.vmap(decode)
    return bits.packed(decode(jnp.asarray(words, jnp.uint32)), bits.E2M1)


def _staged_codes(words: jax.Array, *, axis: int) -> jax.Array:
    """Each of an earlier Dew's staged words' eight E2M1 codes (`STAGED_FORM`'s), uint32 along a new axis of
    the result at `axis`, as `_unstaged` lays them: a rotation, shifts and XORs of the word bring them two a
    register, low half first, a code's sign at its half's bit 15 and its other three bits at bits 6 to 8."""
    turned = (words >> 6) | (words << 26)
    registers = (words ^ turned, words ^ (words << 6), words ^ (turned << 2), words << 2)
    return jnp.stack([((register >> (half + 12)) & 8) | ((register >> (half + 6)) & 7)
                      for register in registers for half in (0, 16)], axis=axis)


def _checked_form(found: set[bytes], expected: bytes, label: str, factory: str) -> None:
    """Refuse a packed matrix whose words were packed by a form (`found`, each digest it states) other than
    this Dew's (`expected`), rows 8958 and 13700."""
    if found != {expected}:
        raise ValueError(f"{label} words packed by form version {', '.join(sorted(f.hex() for f in found))}, "
                         f"where this Dew decodes form version {expected.hex()}: repack them from the source "
                         f"weights (`{factory}`)")


def _digests(stored, size: int) -> set[bytes]:
    """The digests of a stored `form` leaf this process holds (its shards' rows; a stack's one a layer),
    each a row of `size` bytes, none where it holds no shard; refused where a shard holds no whole row."""
    pieces = ([stored] if not isinstance(stored, jax.Array)
              else jax.device_get([shard.data for shard in stored.addressable_shards]))
    found: set[bytes] = set()
    for piece in pieces:
        held = np.asarray(piece)
        if held.ndim == 0 or held.shape[-1] != size or held.size == 0:
            raise ValueError(f"a form digest of {size} bytes stored as {held.shape}")
        found.update(bytes(row) for row in held.reshape(-1, size))
    return found


def _form_field(default: bytes):
    """A packed matrix's `form` field: its encoder's digest, immutable bytes held in its type's tree
    structure, so a program it enters reads it concrete and its product checks it wherever it runs, traced
    or not (`checked`; a transformation keeps it unless code replaces it, row 13700). A checkpoint holds it
    as a leaf of the matrix's record (`stored`)."""
    return dataclasses.field(default=default, metadata={"static": True})


class _Packed:
    """What a packed matrix's types share (`NvFp4`, `TernaryWeights`, `Bf16Window`): their form check
    (`FORM_OF`, this Dew's digest of its encoding, and `FACTORY`, what packs its words) and their dtype."""

    FORM_OF: ClassVar[bytes]
    FACTORY: ClassVar[str]
    # Each is a dataclass, whose fields `columns` replaces.
    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field]]
    form: bytes

    def checked(self):
        """Itself where its words are this Dew's form's (`FORM_OF`), its form a static field's, so under a
        transformation too; refused otherwise: words another encoder packed read wrong through this form's
        decode, so they are repacked from the source weights, never decoded."""
        _checked_form({self.form}, self.FORM_OF, type(self).__name__, self.FACTORY)
        return self

    def admitted(self):
        """Itself, checked (`checked`): the one entry every product reading its words passes."""
        return self.checked()

    @property
    def dtype(self) -> jnp.dtype:
        """The dtype its decode yields (`decoded`), which it is multiplied as: bfloat16."""
        return jnp.dtype(jnp.bfloat16)

    @property
    def shape(self) -> tuple[int, ...]:
        """The matrix's `[..., depth, width]`."""
        raise NotImplementedError

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        """Each field's axes, the matrix's `axes` as the field lays them."""
        raise NotImplementedError

    def columns(self, spans: Sequence[tuple[int, int]]) -> Self:
        """Its output columns in `spans` (`[start, end)` each, side by side) as a matrix of their own, a
        bank's each of its matrices': each field's entries along the width where it holds one a column
        (`leaf_axes`: codes, block scales, a window's meta, a tensor scale a column), else the field whole (a
        tensor scale a matrix), its form its own. Each column's codes and scales are its own alone, so the
        product of it is those columns of its own product, exactly (row 15047: a packed projection's members
        read apart, `dew.nn.dense.column_product`)."""
        return self.along_width(lambda leaf, axis: columns_of(leaf, spans, axis))

    def along_width(self, read: Callable[[jax.Array, int], jax.Array | np.ndarray]) -> Self:
        """This matrix, or each of this bank's, with `read(field, axis)` in place of every field its width
        lies on, along `axis` from the field's end (`leaf_axes`), and any other field as it is."""
        laid = self.leaf_axes((*(None,) * (len(self.shape) - 1), "width"))
        return dataclasses.replace(self, **{
            name: read(getattr(self, name), axes.index("width") - len(axes))
            for name, axes in laid.items() if "width" in axes})

    @property
    def placement_leaf(self) -> jax.Array | np.ndarray:
        """Primary array leaf whose placement governs checkpoint digest sharding."""
        return placement_leaf(self)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NvFp4(_Packed):
    """An NVFP4 matrix `[depth, width]` as the GEMM stores it (row 3621), K-major, each column's depths
    along its row (as a Dense kernel read transposed): its E2M1 codes eight a uint32 in OCP's natural order
    (`words`, `[width, depth / 8]`: word `w`'s code `i` the depth `8w + i`, at bits `4i`, as Blackwell's
    block-scaled MMA and every exporter read them, `bits.packed`), each sixteen consecutive depths' E4M3
    scale (`scales`, `[width, depth / 16]`, in the depths' own order), and the tensor's fp32 scale
    (`scale`, a scalar, or one a column, `[width]`: matrices side by side each its own, a ModelOpt source's
    gate and up members fused, row 13743): each value its code times its block's scale times its tensor's.
    Its words and scales hold whole stages (`NVFP4_STAGE`): the mainloop's stage decode reads each column's
    words and scales as rows a TMA copy takes, at least 16 bytes; a matrix of another depth (gpt-oss's
    2880) holds its depth past its own in zero codes under zero scales (`of`), whose products are zeros,
    its own its `depth`. A bank of experts' matrices (`[groups, depth, width]`, row 4516) leads each field
    with its group axis: `words` `[groups, width, depth / 8]`, `scales` `[groups, width, depth / 16]`,
    `scale` `[groups]` or `[groups, width]`, each expert's matrix its own tensor scale. Its fields are NumPy
    arrays where it was packed on the host (`of`)."""

    words: jax.Array | np.ndarray
    scales: jax.Array | np.ndarray
    scale: jax.Array | np.ndarray
    form: bytes = _form_field(FORM)
    """The version of the form its words were packed by (`FORM`'s bytes, a stack of banks' one), stored with
    them, so a checkpoint's words carry the encoder that packed them (`checked`, `stored`)."""
    depth: int | None = dataclasses.field(default=None, metadata={"static": True})
    """The depth of the matrix it stands for where its words hold more (whole stages past it, zero: `of`),
    None where they hold it whole. Its type's structure, as its form is: a restore's template states it."""
    FORM_OF: ClassVar[bytes] = FORM
    FACTORY: ClassVar[str] = "NvFp4.of"

    def checked(self) -> "NvFp4":
        """Itself, its form this Dew's (`_Packed.checked`), its words uint32 and its block scales E4M3 of the
        same matrices, columns and depth (`scales` `[..., width, words / 2]`: sixteen depths a scale, eight a
        word), and its tensor scale one a matrix or one a column of each (`scale`)."""
        super().checked()
        *leading, width, words = jnp.shape(self.words)
        blocks = (*leading, width, words // 2)
        if (jnp.dtype(self.words.dtype), jnp.dtype(self.scales.dtype), tuple(jnp.shape(self.scales))) != (
                jnp.dtype(jnp.uint32), jnp.dtype(jnp.float8_e4m3fn), blocks) or words % 2:
            raise ValueError(f"an NVFP4 matrix holds uint32 words under float8_e4m3fn block scales {blocks}, "
                             f"got {self.words.dtype} {jnp.shape(self.words)} and {self.scales.dtype} "
                             f"{jnp.shape(self.scales)}")
        if tuple(jnp.shape(self.scale)) not in (tuple(leading), (*leading, width)):
            raise ValueError(f"an NVFP4 matrix's tensor scale is one a matrix {tuple(leading)} or one a "
                             f"column {(*leading, width)}, not {tuple(jnp.shape(self.scale))}")
        return self

    @property
    def columned(self) -> bool:
        """Whether its tensor scale is one a column (`scale`'s `[..., width]`), not one a matrix."""
        return jnp.ndim(self.scale) == jnp.ndim(self.words) - 1

    @classmethod
    @whole_first
    def quantized(cls, x: jax.Array) -> "NvFp4":
        """`x` (`[depth, width]`, or a bank's `[groups, depth, width]`) quantized to NVFP4
        (`bits.nvfp4_coded`, each matrix: its block scales and tensor scale, each value rounded to E2M1),
        its codes, no value decoded, packed in OCP's natural order, resolving Explicit `unreduced` partial
        sums before scaling (row 18766)."""
        x = jnp.asarray(x)

        def one(x):
            codes, scales, scale = bits.nvfp4_coded(jnp.asarray(x, jnp.float32))
            return codes.astype(jnp.uint8), scales, scale

        return cls.of(*(jax.vmap(one) if x.ndim == 3 else one)(x))

    @classmethod
    def of(cls, codes, scales, scale) -> "NvFp4":
        """The matrix of `codes` (`[depth, width]`, or a bank's `[groups, depth, width]`, in the depths' own
        order: each an E2M1 value, or its 4-bit code as a uint8 nibble, its sign bit 3), its block scales
        `scales` (`[..., depth / 16, width]` float8_e4m3fn) and its tensor scale `scale` (one a matrix, or one
        a column, `[..., width]`): a checkpoint's NVFP4 weight, its codes packed in natural order, K-major.
        NumPy codes, scales and scale give a NumPy matrix (packed on the host, nothing copied to a device: a
        load places each expert shard's itself). A depth of no whole stages (`NVFP4_STAGE`) is held to the
        next whole stage in zero codes under zero scales, its own its `depth`."""
        host = isinstance(codes, np.ndarray) and isinstance(scales, np.ndarray)
        xp = np if host and not isinstance(scale, jax.Array) else jnp
        depth = codes.shape[-2]
        if past := -depth % NVFP4_STAGE:
            codes, scales = (xp.pad(field, [(0, 0)] * (field.ndim - 2) + [(0, rows), (0, 0)])
                             for field, rows in ((codes, past), (scales, past // formats_of.NVFP4.depth)))
        return cls(_e2m1_words(codes, xp), xp.swapaxes(scales, -1, -2), xp.asarray(scale, xp.float32),
                   depth=depth if past else None)

    def codes(self, dtype: DTypeLike = jnp.float32) -> jax.Array:
        """Its codes' values (`[..., depth, width]` in `dtype`, float32 by default, each code's E2M1 value) in
        the depths' own order, its own depth's (`shape`)."""
        return jnp.swapaxes(_natural_codes(self.words, dtype)[..., :self.shape[-2]], -1, -2)

    @property
    def block_scales(self) -> jax.Array | np.ndarray:
        """Its block scales of its own depth (`[..., width, depth / 16]`, `scales` short of a stage's held
        past it): a block-scaled product's (`NvFp4Block.of`), whose blocks are its own depth's."""
        return self.scales[..., :self.shape[-2] // formats_of.NVFP4.depth]

    def stage_values(self) -> jax.Array:
        """Its values over `bits.NVFP4_OWED` and the tensor scale, exactly, in bfloat16, as its words lie
        (`[..., width, depth]`, K-major): each code times its block's scale over 2^8, as Rime's read forms it.
        A product reads them transposed (`gemm.decoded_product`): decoded depth-major, every call past a
        decode's rows wrote its whole bank turned across memory."""
        from dew.nn.sharding import explicit_spec, spec_partitions

        owed = bits.scales_decoded(jax.lax.bitcast_convert_type(self.scales, jnp.uint8)) * jnp.float32(
            1 / bits.NVFP4_OWED)
        codes = _natural_codes(self.words, jnp.float32)
        # Each block's scale over its depths; a split depth's placement stated (JAX asks it of a repeat along
        # a split axis), any other JAX keeps itself (row 14097). Every depth its words hold, then its own
        # (`shape`): a split depth's own whole on each device where its words' blocks are, not where its own
        # blocks are (gpt-oss's 2880 over eight devices: its 180 blocks no whole number a device).
        placed = explicit_spec(codes)
        deep = placed if placed is not None and spec_partitions(placed.spec)[-1] is not None else None
        held = codes * jnp.repeat(owed, formats_of.NVFP4.depth, axis=-1, out_sharding=deep)
        return held[..., :self.shape[-2]].astype(jnp.bfloat16)

    def decoded(self) -> jax.Array:
        """Its values (`stage_values`) depth-major, `[..., depth, width]`, for a caller that holds a matrix
        so."""
        return jnp.swapaxes(self.stage_values(), -1, -2)

    def values(self) -> jax.Array:
        """Its values in float32 (`[..., depth, width]`): each code times its block's scale and its tensor
        scale (one a matrix, or one a column, `columned`), the exact product rounded once, a subnormal among
        them and an overflow an infinity (`float_bits.owed_product` of `decoded`'s, which owe
        `bits.NVFP4_OWED`)."""
        held = self.admitted()
        scale = jnp.asarray(held.scale, jnp.float32)
        scale = scale[..., None, :] if held.columned else scale[..., None, None]
        return owed_product(held.decoded(), scale, round(math.log2(bits.NVFP4_OWED)))

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the matrix it stands for: `[depth, width]`, a bank's `[groups, depth, width]`, its own
        depth where its words hold more (`depth`)."""
        *groups, width, words = self.words.shape
        return (*groups, bits.E2M1.codes_per_word * words if self.depth is None else self.depth, width)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        """The logical axes of each of its leaves, in their order, where the matrix it stands for is laid out
        along `axes` (`[..., depth, width]`, any axes before them a bank's or a stack's): its words' and block
        scales' `[..., width, depth / 8 or depth / 16]`, its tensor scales' the leading ones, and its width
        where they are one a column (`columned`), its form none (a static field). The one statement of how its
        layout follows the matrix's, which placing a packed bank reads (row 11734). By each leaf's field name,
        in its fields' order (the leaves', as `jax.tree_util.register_dataclass` flattens it)."""
        *leading, depth, width = axes
        return {"words": (*leading, width, depth), "scales": (*leading, width, depth),
                "scale": (*leading, width) if self.columned else tuple(leading)}

    def layer(self, index: jax.Array, groups: int | None = None) -> "NvFp4":
        """A stack of banks' bank at layer `index` (a traced index): its fields led by a layers axis before
        their group axis (a scanned load's stacked banks, row 4861), each field's slice at it; its first
        `groups` matrices where given (a layer holding more than its call's groups reads its first,
        `grouped_rows.layer_matrices`, row 17892)."""
        return NvFp4(*(jax.lax.dynamic_index_in_dim(jnp.asarray(field), index, keepdims=False)[:groups]
                       for field in (self.words, self.scales, self.scale)), form=self.form, depth=self.depth)


def columns_of(leaf: jax.Array | np.ndarray, spans: Sequence[tuple[int, int]],
               axis: int) -> jax.Array | np.ndarray:
    """`leaf`'s entries in `spans` (`[start, end)` each, side by side, in their order) along `axis`: a packed
    matrix's output columns, which its fields lay along their width's axis (`_Packed.columns`,
    `TernaryWeights.columns`). A host array's are a host array."""
    xp = np if isinstance(leaf, np.ndarray) else jnp
    index = [slice(None)] * np.ndim(leaf)
    parts = []
    for start, end in spans:
        index[axis] = slice(start, end)
        parts.append(leaf[tuple(index)])
    return parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=axis)


def _e2m1_values(codes: jax.Array) -> jax.Array:
    """E2M1 codes' values (`bits.nvfp4_coded`'s codes, a nibble each), float32, formed from each code's
    fields by integer arithmetic (`bits.decoded`): XLA fuses it into what reads the codes and each value lies
    where its code does, where a read of the codes' table was a gather of its own."""
    return bits.decoded(jnp.asarray(codes, jnp.uint32), bits.E2M1)


def _natural_codes(words: jax.Array | np.ndarray, dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Each word's packed E2M1 codes (`[..., words]` uint32 along a K-major row, `bits.packed`'s) as their
    values in `dtype`, `[..., 8 * words]`, a word's codes its consecutive depths (row 8718)."""
    return _e2m1_values(bits.unpacked(jnp.asarray(words, jnp.uint32), bits.E2M1)).astype(dtype)


@functools.cache
def _unstaging(depth: int, group: int, code_width: int, depth_fn, label: str) -> tuple[int, ...]:
    """The order of a `depth`-deep staged matrix's axes `(group, word, code)` (its word rows' codes, as
    `_staged_rows` reads them) along the depths' own order: by the stride of the depth `depth_fn` declares
    on each, the largest first, so a group's codes laid by its words and their codes in that order lie in the
    depths' order, each group where it lay. Refused unless that transposition puts every staged code of
    every group at the very depth `_staged_rows` gives it, each depth once (a declaration no transposition
    of those axes states, which no reshape undoes; row 14097)."""
    rows = _staged_rows(depth, group, code_width, depth_fn, label)
    shape = (depth // group, group * code_width // 32, 32 // code_width)
    origin = depth_fn(0, 0, 0)
    strides = [depth_fn(*unit) - origin for unit in np.eye(3, dtype=np.int64)]
    order = tuple(int(axis) for axis in np.argsort(strides)[::-1])
    laid = rows.reshape(shape).transpose(order).reshape(-1)
    if order[0] != 0 or not np.array_equal(laid, np.arange(depth)):
        raise ValueError(f"{depth_fn.__name__} is no transposition of a staged group's words and codes")
    return order


def _unstaged(words: jax.Array, codes_of, group: int, code_width: int, depth_fn, label: str) -> jax.Array:
    """The codes of K-major staged `words` (`[width, depth * code_width / 32]`) in the depths' own order,
    `[width, depth]`: `codes_of(words, axis=)` makes each word's codes along a new axis, laid within its group
    where the depth `depth_fn` declares has it (`_unstaging`, the one statement of the order its packing and
    form digest read, `_staged_rows`). So the staged order is undone as each code is made, by broadcasts and
    reshapes alone, and XLA decodes a matrix in one pass; made word by word and then transposed, a bank's
    codes were written whole in float32 between passes. A depth an Explicit axis splits by whole groups
    keeps its placement; mesh axes that cut a group (a 256-deep matrix split four ways) are gathered off the
    words while their groups are undone, and the codes split by them again after, where a gather across the
    depth had no placement and a reshape put them on fewer groups than devices (row 14097)."""
    from dew.mesh import mesh_axes
    from dew.nn.sharding import explicit_spec, spec_partitions

    width, depth = words.shape[0], words.shape[1] * 32 // code_width
    # Its depth whole groups and its declaration a transposition of them, checked at this depth: a word's
    # codes (axis 2 of a group's, words and codes) before its group's words or after them.
    order = _unstaging(depth, group, code_width, depth_fn, label)
    codes = functools.partial(codes_of, axis=1 + order.index(2))
    groups = depth // group
    grouped = (width, groups, group * code_width // 32)

    def unstage(words: jax.Array, whole: jax.sharding.NamedSharding | None = None) -> jax.Array:
        # `whole`, a depth split by whole groups, stated where the reshapes split and join it; any other
        # placement JAX keeps through them itself.
        if whole is None:
            return codes(words.reshape(grouped)).reshape(width, depth)
        columns, split = spec_partitions(whole.spec, 2)
        held = words.reshape(grouped, out_sharding=jax.sharding.NamedSharding(
            whole.mesh, whole.spec.update(partitions=(columns, split, None))))
        return codes(held).reshape(width, depth, out_sharding=whole)

    given = explicit_spec(words)
    if given is None or spec_partitions(given.spec)[1] is None:
        return unstage(words)
    # The words' own placement, its reduction kept (`explicit_spec` states the entries alone), as every
    # reshape and reshard places it.
    placed = jax.sharding.NamedSharding(given.mesh, jax.typeof(words).sharding.spec.update(
        partitions=spec_partitions(given.spec)))
    columns, splitting = spec_partitions(given.spec)[0], mesh_axes(spec_partitions(given.spec)[1])
    # The leading mesh axes whose devices together divide the groups split them whole; any after them cut.
    kept: list[str] = []
    for name in splitting:
        if groups % math.prod(placed.mesh.shape[axis] for axis in (*kept, name)):
            break
        kept.append(name)
    if len(kept) == len(splitting):
        return unstage(words, placed)
    entry = None if not kept else kept[0] if len(kept) == 1 else tuple(kept)
    whole = jax.sharding.NamedSharding(placed.mesh, placed.spec.update(partitions=(columns, entry)))
    return jax.sharding.reshard(unstage(jax.sharding.reshard(words, whole), whole if kept else None), placed)


def _e2m1_words(codes, xp=jnp):
    """`codes` (`[..., depth, width]` in the depths' own order: E2M1 values, or uint8 nibbles, the codes
    themselves) as an `NvFp4`'s words, uint32 `[..., width, depth / 8]`, by `xp`'s arrays (NumPy's on the
    host)."""
    if codes.dtype != np.uint8:
        codes = bits.encoded(codes.astype(xp.float32).view(xp.uint32), bits.E2M1, xp).astype(xp.uint8)
    return bits.packed(codes.swapaxes(-1, -2), bits.E2M1, xp)


def _rounding(x, rounded_to: DTypeLike | None) -> np.dtype | None:
    """The dtype a quantization of `x` first rounds its values to (`MxFp8.quantized`'s `rounded_to`): None
    where none is given or it is `x`'s own, whose values it holds already."""
    if rounded_to is None or jnp.dtype(rounded_to) == jnp.dtype(x.dtype):
        return None
    return jnp.dtype(rounded_to)


def _source_blocks(x, depth, transpose):
    """Split the contraction in place and return its within-block axis."""
    axis = x.ndim - (2 if transpose else 1)
    return x.reshape(*x.shape[:axis], x.shape[axis] // depth, depth, *x.shape[axis + 1:]), axis + 1


@whole_first
def mxfp8_normalized(blocks: jax.Array, axis: int, dtype) -> tuple[jax.Array, jax.Array]:
    """OCP MX's normalization of each block of `blocks` (its values along `axis`): the values times their
    E8M0 scale's exact reciprocal power in `dtype`, the scale their largest binary exponent less eight, and
    the scale bytes, kept along `axis` (`mxfp8_scale_bytes` of `largest_magnitude`). Even the least scale's
    reciprocal is normal: a float32 peak's exponent is at most 127, so its reciprocal scale's lies in [-119,
    127], and float64 holds the whole E8M0 range; no subnormal divisor is formed. Rounding to E4M3 is each
    caller's own (XLA's convert, a launch's saturating one)."""
    peak = largest_magnitude(blocks, axis, keepdims=True)
    exponent, stored = mxfp8_scale_bytes(peak.astype(dtype))
    return blocks.astype(dtype) * exact_power2(-exponent, dtype), stored


class ScaleTile(NamedTuple):
    rows: int
    columns: int
    lanes: int
    order: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return self.lanes, self.rows * self.columns // self.lanes


@functools.cache
def scale_tile() -> ScaleTile:
    """Read the shared block-scale layout when a quantizer or product first needs it."""
    return ScaleTile(*_rime.block_scale_layout())


def scale_tiles(rows: int, scales: int) -> tuple[int, int, int, int]:
    """The shared-memory shape of tiled scales for a block-scaled product."""
    tile = scale_tile()
    return (rows // tile.rows, scales // tile.columns, *tile.shape)


def scales_tileable(shape: tuple[int, ...]) -> bool:
    """Whether block scales [..., rows, scales] fill whole tiles."""
    *_, rows, columns = shape
    tile = scale_tile()
    return rows % tile.rows == 0 and columns % tile.columns == 0


def _in_tile_order(split: jax.Array, lead: int) -> jax.Array:
    """Permute the five tile axes following the batch axes."""
    return jnp.transpose(split, (*range(lead), *(lead + axis for axis in scale_tile().order)))


def scales_tiled(scales: jax.Array, placed: jax.sharding.NamedSharding | None = None) -> jax.Array:
    """Block scales `[..., rows, scales]` laid out in their tiles (`scale_tiles`): row `i`'s scale `j` at
    `[i // 128, j // 4, i % 32, (i // 32) % 4 * 4 + j % 4]` (`scale_tiles`), as
    `async_copy_scales_to_tmem` documents their preparation. `placed`, the scales' Explicit placement
    (`sharding.explicit_spec`) where an axis splits them, each device's share whole tiles: its rows' split
    the tiles' rows', its scales' the tiles' columns'."""
    *lead, rows, columns = scales.shape
    tile = scale_tile()
    *lead_p, rows_p, columns_p = (None,) * scales.ndim if placed is None else placed.spec
    split = scales.reshape(*lead, rows // tile.rows, tile.rows // tile.lanes, tile.lanes,
                           columns // tile.columns, tile.columns,
                           out_sharding=_placed(placed, *lead_p, rows_p, None, None, columns_p, None))
    return _in_tile_order(split, len(lead)).reshape(
        *lead, *scale_tiles(rows, columns),
        out_sharding=_placed(placed, *lead_p, rows_p, columns_p, None, None))


def scales_untiled(tiled: jax.Array, placed: jax.sharding.NamedSharding | None = None) -> jax.Array:
    """Block scales laid out in their tiles (`scales_tiled`'s `[..., rows // 128, scales // 4, 32, 16]`)
    back in their rows, `[..., rows, scales]`: the same order undone. `placed`, the tiles' Explicit
    placement where an axis splits them (`scales_tiled`'s)."""
    *lead, row_tiles, column_tiles, lanes, _ = tiled.shape
    *lead_p, rows_p, columns_p, _, _ = (None,) * tiled.ndim if placed is None else placed.spec
    tile = scale_tile()
    split = tiled.reshape(*lead, row_tiles, column_tiles, lanes, tile.rows // lanes, tile.columns,
                          out_sharding=_placed(placed, *lead_p, rows_p, columns_p, None, None, None))
    rows = _in_tile_order(split, len(lead))
    return rows.reshape(*lead, row_tiles * tile.rows, column_tiles * tile.columns,
                        out_sharding=_placed(placed, *lead_p, rows_p, columns_p))


def _placed(placed: jax.sharding.NamedSharding | None, *partitions) -> jax.sharding.NamedSharding | None:
    """`partitions` on `placed`'s mesh, None where nothing is placed."""
    return None if placed is None else jax.sharding.NamedSharding(placed.mesh,
                                                                  jax.sharding.PartitionSpec(*partitions))


def _tiles_field():
    """A block-scaled operand's `tiled` field (`MxFp8.tiled`, `NvFp4Block.tiled`): static, the layout of its
    scales a fact of its type's tree structure, read concrete wherever a program reads the operand."""
    return dataclasses.field(default=False, metadata={"static": True})


@overload
def scales_in_tiles(scales: jax.Array) -> jax.Array: ...
@overload
def scales_in_tiles(scales: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct: ...
def scales_in_tiles(scales):
    """Block scales `[..., rows, scales]`, an array or its spec, in their block-scale tiles as Rime's
    block-scaled products read them (`scales_tiled`; a spec, `scale_tiles`' shape): rows and
    scales a row padded to whole tiles (`_tiled_extents`) with unit scales, which multiply the codes the
    products read past the operand's own (zeros: their launch's padding, a bounded load's fill), so a
    projection of any whole blocks (SmolLM2's 576, eighteen scales a row) takes the block-scaled products. An
    Explicit axis splitting them splits them into each device's whole tiles (`tiled_on_devices`), padding
    none of a split dimension."""
    from dew.nn.sharding import explicit_spec

    *lead, rows, columns = scales.shape
    padded = _tiled_extents(rows, columns)
    if isinstance(scales, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct((*lead, *scale_tiles(*padded)), scales.dtype)
    if padded != (rows, columns):
        grown = [(0, 0)] * len(lead) + [(0, padded[0] - rows), (0, padded[1] - columns)]
        scales = jnp.pad(scales, grown, constant_values=jnp.ones((), scales.dtype))
    return scales_tiled(scales, explicit_spec(scales))


def tiled_on_devices(scales: jax.Array) -> bool:
    """Whether block scales `[..., rows, scales]` lay out in their tiles where they lie (`scales_in_tiles`):
    no Explicit axis splitting their rows or their scales, or each device's share of them whole tiles
    from the same layout. A partial tile stays in row order."""
    from dew.mesh import mesh_axes
    from dew.nn.sharding import explicit_spec

    placed = explicit_spec(scales)
    if placed is None:
        return True
    *_, rows, columns = scales.shape
    *_, rows_p, columns_p = placed.spec

    def devices(entry) -> int:
        return math.prod(placed.mesh.shape[axis] for axis in mesh_axes(entry))

    tile = scale_tile()
    return (rows_p is None or rows % (tile.rows * devices(rows_p)) == 0) and (
        columns_p is None or columns % (tile.columns * devices(columns_p)) == 0)


def _tiled_extents(rows: int, scales: int) -> tuple[int, int]:
    """Round both logical axes up to whole block-scale tiles."""
    tile = scale_tile()
    return (-(-rows // tile.rows) * tile.rows, -(-scales // tile.columns) * tile.columns)


@overload
def scales_in_rows(scales: jax.Array, extents: tuple[int, int]) -> jax.Array: ...
@overload
def scales_in_rows(scales: jax.ShapeDtypeStruct, extents: tuple[int, int]) -> jax.ShapeDtypeStruct: ...
def scales_in_rows(scales, extents):
    """Block scales in their tiles (`scales_in_tiles`'), an array or its spec, back in rows `[..., rows,
    scales]` (`scales_untiled`, each device's tiles its own rows where an Explicit axis splits
    them), the operand's own `extents` (its rows and scales a row: its codes'), their tiles' padding
    dropped: what reads a row's scales reads, a decode or a gather."""
    from dew.nn.sharding import explicit_spec

    rows, columns = extents
    if isinstance(scales, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct((*scales.shape[:-4], rows, columns), scales.dtype)
    return scales_untiled(scales, explicit_spec(scales))[..., :rows, :columns]


def scale_extents(operand) -> tuple[int, int]:
    """A block-scaled operand's rows and scales a row (`scales_in_rows`' `extents`; an `NvFp4Block`'s, else
    an MX one's, `MxFp8` or its `Laid`): its codes' rows and their depth in its blocks."""
    *_, rows, depth = operand.codes.shape
    return rows, depth // formats_of.block_format(operand.codes.dtype).depth


def _row_scales(operand) -> jax.Array:
    """A block-scaled operand's scales (`MxFp8`'s, `NvFp4Block`'s) a row of its codes each, `[..., rows,
    depth / block]`, wherever they lie (`tiled`'s tiles, `scales_in_rows`)."""
    return scales_in_rows(operand.scales, scale_extents(operand)) if operand.tiled else operand.scales


def row_count(rows: "jax.Array | MxFp8") -> int:
    """The rows of a product's operand, plain or `MxFp8` codes."""
    return rows.codes.shape[0] if isinstance(rows, MxFp8) else rows.shape[0]


def rows_in_blocks(rows: "jax.Array | MxFp8") -> "jax.Array | MxFp8":
    """`rows` padded with zero rows to whole 128-row scale blocks (`product.SCALE_DEPTH`), an `MxFp8`
    operand's codes with them and its scales with zero E8M0 bytes (`0x00`), as they lie already where
    they are whole; a block of zero rows where there are none."""
    count = row_count(rows)
    extra = -count % formats_of.SCALE_DEPTH if count else formats_of.SCALE_DEPTH
    if not extra:
        return rows
    if not isinstance(rows, MxFp8):
        return jnp.pad(rows, ((0, extra), (0, 0)))
    scales = _row_scales(rows)
    zero = jax.lax.bitcast_convert_type(jnp.zeros((extra, scales.shape[1]), jnp.uint8),
                                        formats_of.MXFP8.scale)
    return MxFp8(jnp.pad(rows.codes, ((0, extra), (0, 0))), jnp.concatenate([scales, zero], axis=0))


def whole_scale_tiles(x, block: int, *, transpose: bool, copies: int = 1) -> bool:
    """Whether a quantization of `x` (blocks of `block` along its last axis, along its rows where
    `transpose`) lays its scales in whole tiles (`scales_tileable`), which its launch stores as
    it quantizes them (`rime.block_quantize`'s `tiled_scales`); else they are padded to tiles after it
    (`laid_scales`)."""

    rows, depth = (x.shape[-1], x.shape[-2]) if transpose else x.shape[-2:]
    return scales_tileable((rows, depth // block * copies))


def laid(scales, tiled: bool, whole: bool = False) -> tuple[jax.Array, bool]:
    """A quantization's scales as its caller asks for them (`tiled`) and whether they are tiled: as a launch
    stored them where it laid them in whole tiles (`whole`, asked only of tiled scales); else in rows, laid
    in tiles now (`scales_in_tiles`) where they lay out so where they lie (`tiled_on_devices`), as they are
    otherwise, which the block-scaled products read alike."""
    if tiled and whole:
        return scales, True
    if tiled and tiled_on_devices(scales):
        return scales_in_tiles(scales), True
    return scales, False


def laid_scales(scales, tiled: bool, whole: bool):
    """`laid`'s scales of a quantize launch, which lays them whole on each device it runs on."""
    return laid(scales, tiled, whole)[0]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MxFp8:
    """An MXFP8 operand (OCP MX: E4M3 codes, a power-of-two E8M0 scale every 32 depths, `product.MXFP8`):
    `codes` float8_e4m3fn `[..., depth]`, the depth K-major (last), and `scales` float8_e8m0fnu
    `[..., depth / 32]`, each value its code times its block's scale. Rows `[rows, depth]` or a grouped
    product's matrices `[groups, width, depth]`, as Blackwell's block-scaled tensor cores read both. `tiled`:
    its scales laid in their block-scale tiles (`scales_tiled`'s `[..., rows / 128, depth / 128,
    32, 16]`), as the template's products read them, written so by the quantization that formed them."""

    codes: jax.Array
    scales: jax.Array
    tiled: bool = _tiles_field()

    @classmethod
    @whole_first
    def quantized(cls, x: jax.Array, *, transpose: bool = False, live: jax.Array | None = None,
                  rounded_to: DTypeLike | None = None, tiled: bool = False) -> "MxFp8":
        """OCP MX: scale each 32 values by their largest binary exponent less eight,
        then round and saturate to E4M3. Reduce in source layout, even when the product
        needs its last two axes transposed, and write the codes in contraction order.
        `live`, an int32 scalar: the rows (the last axis but one) from it on read as zeros. `rounded_to`, a
        dtype each value is first rounded to (a wider master's values in the compute dtype, as
        `precision.rounded_operand` holds them), where the quantization reads it: no copy of them made.
        `tiled`, its scales in their block-scale tiles (`MxFp8.tiled`), padded to whole ones
        (`scales_in_tiles`)."""
        from dew.nn import derivative_kinds
        from dew.nn.derivatives import marked

        x = jnp.asarray(x)
        rounded = _rounding(x, rounded_to)
        # One stated span whichever route runs (`derivative_kinds.Quantized`), a product's epilogue to fuse.
        kind = derivative_kinds.Quantized("mxfp8", formats_of.MXFP8.depth, transpose, masked=live is not None,
                                          rounded=None if rounded is None else rounded.name, tiled=tiled)
        if cls is MxFp8:
            fn = functools.partial(_mxfp8_quantize, transpose=transpose, rounded=rounded, tiled=tiled)
        else:
            def fn(x, live):
                return _mxfp8_quantize_as(cls, x, live, transpose=transpose, rounded=rounded, tiled=tiled)
        return marked(kind, fn)(x, live)

    @classmethod
    @whole_first
    def quantized_both(cls, x: jax.Array, *, live: jax.Array | None = None,
                       rounded_to: DTypeLike | None = None,
                       tiled: tuple[bool, bool] = (False, False)) -> "tuple[MxFp8, MxFp8]":
        """`quantized(x)` and `quantized(x, transpose=True)`, each `tiled` as given (a product's rows and its
        kernel gradient's of one source: an input gradient's and a kernel gradient's cotangent): both from one
        launch reading `x` once where the quantization's selector takes both (`mx_quantize.quantized_both`),
        else each as `quantized` makes it. Its derivative is zero, a rounding's."""
        from dew.nn.kernels import mx_quantize

        x = jnp.asarray(x)
        rounded = _rounding(x, rounded_to)
        wholes = tuple(placed and whole_scale_tiles(x, formats_of.MXFP8.depth, transpose=transpose)
                       for placed, transpose in zip(tiled, (False, True), strict=True))
        launched = mx_quantize.quantized_both(x, live=live, rounded_to=rounded, tiled=(wholes[0], wholes[1]))
        if launched is None:
            return (cls.quantized(x, live=live, rounded_to=rounded_to, tiled=tiled[0]),
                    cls.quantized(x, transpose=True, live=live, rounded_to=rounded_to, tiled=tiled[1]))
        rows, columns = (cls(codes, *laid(scales, placed, whole))
                         for (codes, scales), placed, whole in zip(launched, tiled, wholes, strict=True))
        return rows, columns

    @overload
    @classmethod
    def gated(cls, joined: jax.Array, activation, *, out_dtype, tiled: bool = False,
              kept: Literal[False] = False) -> "MxFp8": ...
    @overload
    @classmethod
    def gated(cls, joined: jax.Array, activation, *, out_dtype, tiled: bool = False,
              kept: Literal[True]) -> "tuple[MxFp8, jax.Array]": ...
    @classmethod
    @whole_first
    def gated(cls, joined: jax.Array, activation, *, out_dtype, tiled: bool = False,
              kept: bool = False) -> "MxFp8 | tuple[MxFp8, jax.Array]":
        """`quantized(activation(gate, up).astype(out_dtype), tiled=tiled)` of a joined product
        `[..., rows, 2 * width]`, its gate's columns then its up's (a gated MLP's first projections side by
        side), each half taken in `out_dtype` and the activation computed there whichever route runs: one
        launch where the quantization's selector takes it (`mx_quantize.gated`), the activation stored only
        where `kept`; else the activation in XLA and its quantization. Its derivative is zero, a rounding's:
        a caller's own differentiates the activation (`projections`' chain). Where `kept`, with the activation
        itself in `out_dtype`, the one launch's or XLA's (`mx_quantize.gated_launch`'s `kept`)."""
        from dew.nn.kernels import mx_quantize

        joined = jnp.asarray(joined)
        launched = mx_quantize.gated(joined, activation, out_dtype=out_dtype, tiled=tiled, kept=kept)
        if launched is not None:
            codes, scales, *values = launched
            coded = cls(codes, scales, tiled=tiled)
            return (coded, values[0]) if kept else coded
        # Both halves in `out_dtype`, as the launch takes them: one arithmetic whichever route runs.
        width = joined.shape[-1] // 2
        hidden = activation(*(each.astype(out_dtype) for each in (joined[..., :width], joined[..., width:])))
        hidden = jax.lax.stop_gradient(hidden.astype(out_dtype))
        coded = cls.quantized(hidden, tiled=tiled)
        return (coded, hidden) if kept else coded

    @classmethod
    def _arithmetic(cls, x: jax.Array, *, transpose: bool, live: jax.Array | None = None,
                    rounded_to: np.dtype | None = None, tiled: bool = False) -> "MxFp8":
        """`quantized`'s arithmetic in XLA, no selector asked."""
        from dew.nn import fake_quant

        if rounded_to is not None:
            # Its barrier keeps XLA's excess precision from erasing the round trip (`rounded_operand`'s).
            x = rounded_operand(x, rounded_to)
        x = live_rows(x, live)
        wide = at_least_fp32(x.dtype)
        if x.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64):
            x = x.astype(wide)
        blocks, axis = _source_blocks(x, formats_of.MXFP8.depth, transpose)
        scaled, stored = mxfp8_normalized(blocks, axis, wide)
        scaled = scaled.reshape(x.shape)
        scales = jax.lax.bitcast_convert_type(stored.squeeze(axis).astype(jnp.uint8), formats_of.MXFP8.scale)
        if transpose:
            scaled, scales = scaled.swapaxes(-1, -2), scales.swapaxes(-1, -2)
        return cls(fake_quant.fp8_codes(scaled, stored=True), *laid(scales, tiled))

    @classmethod
    def concatenated(cls, parts: Sequence["MxFp8"], *, depth: bool = False) -> "MxFp8":
        """Operands (`[..., rows, depth]` each) one operand of their rows (one depth), or with `depth` of
        their depths (one count of rows): each block's codes and scale its own, so a quantization of several
        sources joined is their quantizations' (matrices side by side along their columns, quantized
        transposed or along their width), joined after quantizing rather than before. Tiled scales joined
        at their tiles (`tiled`) where every part's but the last is whole tiles along the joined axis; else
        in rows, each part's tiles' padding dropped (`scales_in_rows`), and laid in tiles again (row 17014:
        two 576-row operands, the first's scale rows padded to 640, are 1152 rows of whole tiles). Parts laid
        apart (one where its devices hold whole tiles, one where they hold none, `laid`) join in rows.
        Parts an Explicit mesh places apart (a whole bank's launch beside a split one's) are placed alike
        first (`sharding.placed_alike`, the joined axis whole where they place it apart)."""
        def joined_at(arrays: list, axis: int) -> jax.Array:
            return jnp.concatenate(placed_alike(arrays, whole={axis % arrays[0].ndim}), axis=axis)

        if len(parts) == 1:
            return parts[0]
        tiled = all(part.tiled for part in parts)
        if not tiled:
            parts = [cls(part.codes, _row_scales(part), tiled=False) for part in parts]
        axis = 1 if depth else 0
        codes, scales = (-1, -3 if tiled else -1) if depth else (-2, -4 if tiled else -2)
        joined = joined_at([part.codes for part in parts], codes)
        extents = [scale_extents(part) for part in parts]
        # A part's tile padding along the joined axis would lie inside the joined operand: such scales are
        # joined in rows and tiled again. The other axis's padding, common to every part, joins at the
        # tiles, and the decoder drops it.
        if tiled and any(_tiled_extents(*each)[axis] != each[axis] for each in extents[:-1]):
            rows = [scales_in_rows(part.scales, each) for part, each in zip(parts, extents, strict=True)]
            return cls(joined, *laid(joined_at(rows, codes), tiled=True))
        return cls(joined, joined_at([part.scales for part in parts], scales), tiled)

    @staticmethod
    def laid(x, *, transpose: bool = False) -> "Laid":
        """`quantized`'s operand of `x` abstract: its codes and scales as shapes and dtypes alone, what a
        product's selector weighs before any quantization runs (`gemm.scaled_plan`)."""
        return Laid.of(x, jnp.float8_e4m3fn, transpose=transpose)

    @classmethod
    @whole_first
    def dequantized(cls, x: jax.Array, *, transpose: bool = False, dtype=jnp.float32) -> jax.Array:
        """`x`'s values quantized (`quantized`'s, along its rows with `transpose`) and decoded (`decoded`'s in
        `dtype`), in `x`'s own layout: one launch where its selector takes the call, the codes never stored
        (`mx_quantize.decoded_launch`), else the two in XLA."""
        from dew.nn.kernels import mx_quantize

        x = jnp.asarray(x)
        if mx_quantize.launched(mx_quantize.QUANTIZE, x, transpose=transpose):
            # Its derivative zero, a rounding's: the launch reads `x` past a gradient stop.
            return mx_quantize.decoded_launch(jax.lax.stop_gradient(x), transpose=transpose, dtype=dtype)
        values = cls._arithmetic(x, transpose=transpose).decoded(dtype)
        return values.swapaxes(-1, -2) if transpose else values

    def decoded(self, dtype=jnp.float32) -> jax.Array:
        """Each E4M3 code times its E8M0 scale in `dtype`, with one destination rounding. A NaN code keeps
        its sign at a valid scale; scale byte 255 gives a positive quiet NaN (OCP MX 5.4.1)."""
        exponent, invalid = e8m0_exponents(_row_scales(self))
        exponent, invalid = (jnp.repeat(x, formats_of.MXFP8.depth, axis=-1) for x in (exponent, invalid))
        return _decode_mxfp8(jax.dtypes.canonicalize_dtype(dtype), self.codes, exponent, invalid)


class Laid(NamedTuple):
    """A block-scaled operand's codes and scales as shapes and dtypes alone (`MxFp8.laid`): its scales in
    rows (`tiled` false, as an operand states it, `MxFp8.tiled`), as a selector plans a call before its
    quantizations choose their layout."""

    codes: jax.ShapeDtypeStruct
    scales: jax.ShapeDtypeStruct
    tiled: bool = False

    @classmethod
    def of(cls, x, dtype, *, transpose: bool, slices: tuple = ()) -> "Laid":
        """The contraction, including each encoded slice, and its block scales before layout."""
        fmt = formats_of.block_format(dtype)
        shape = (*x.shape[:-2], x.shape[-1], x.shape[-2]) if transpose else tuple(x.shape)
        depth = shape[-1] * (len(slices) or 1)
        return cls(jax.ShapeDtypeStruct((*shape[:-1], depth), dtype),
                   jax.ShapeDtypeStruct((*shape[:-1], depth // fmt.depth), fmt.scale))


def _mxfp8_scale_arithmetic(dtype, codes, exponents, invalid):
    """Each code times its block's power of two in `dtype` (at least fp32's width), rounded once to `dtype`:
    two normal factors even at the least E8M0 scale, so the product is exact wherever it is normal."""
    wide = at_least_fp32(dtype)
    values = codes.astype(wide)
    values = jnp.where(exponents == -127, values * jnp.asarray(0.5, wide), values)
    powers = exact_power2(jnp.maximum(exponents, -126), jnp.finfo(wide).dtype)
    return (values * jnp.where(invalid, jnp.asarray(jnp.nan, wide), powers)).astype(dtype)


def _mxfp8_decoded(dtype, codes, exponents, invalid):
    """The codes at their blocks' scales (`_mxfp8_scale_arithmetic`), each NaN OCP MX's: a NaN code's its
    stored sign, the NaN scale's positive; an integer `dtype`'s values the fp32 ones converted."""
    landing = dtype if jnp.issubdtype(dtype, jnp.inexact) else jnp.dtype(jnp.float32)
    landed = _mxfp8_scale_arithmetic(landing, codes, exponents, invalid)
    # Read the E4M3 sign from storage; an invalid E8M0 scale instead denotes an unsigned NaN.
    stored = jax.lax.bitcast_convert_type(codes, jnp.uint8)
    special = (stored & np.uint8(0x7F)) == np.uint8(0x7F)
    negative = (stored == np.uint8(0xFF)) & ~invalid
    return jnp.where(special | invalid, quiet_nan(negative, landed.dtype), landed).astype(dtype)


def _decode_mxfp8(dtype, codes, exponents, invalid):
    """The codes decoded at their blocks' scales (`_mxfp8_decoded`), linear in the codes
    (`generation.linear_map`): its tangent the same decode at the codes' direction, its transpose the
    arithmetic narrowed only to the stored code type, at every order. Its functions close over no traced
    value (the codes' type read before them), so a launch's body holding the map keys its kernel across
    processes (`kept_lowerings._hook_key`)."""
    if not jnp.issubdtype(dtype, jnp.inexact):
        return _mxfp8_decoded(dtype, codes, exponents, invalid)
    stored = codes.dtype

    def applied(scales, direction):
        return _mxfp8_decoded(dtype, direction, *scales)

    def pulled(scales, cotangent):
        wide = at_least_fp32(dtype)
        return _mxfp8_scale_arithmetic(wide, cotangent, *scales).astype(stored)

    return generation.linear_map(applied, pulled, (exponents, invalid), codes)


def mxfp8_scale_bytes(largest: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A 32-value block's MXFP8 scale from its largest magnitude `largest` (float32's, or a float64 truth's),
    read from its own exponent field (`float_bits.raw_fields`): the exponent its codes are scaled by (int32,
    the magnitude's binade less E4M3's largest's 8, clipped to E8M0's -127 to 127: a zero's or a subnormal's
    -127) and its stored E8M0 byte (uint32, the exponent plus 127); a block whose largest is an infinity or a
    NaN (the field all ones) its codes at a unit scale (0) and its byte the NaN scale `0xFF` (row 13164).
    Integer arithmetic on the bits alone: the one mapping `MxFp8.quantized` and the GEMM's quantizing
    epilogue (`quantized._mxfp8_quantize_epilogue`, in a kernel) share (row 13249)."""
    limits = jnp.finfo(largest.dtype)
    biased = raw_fields(largest)[2].astype(jnp.int32)
    finite = biased != (1 << limits.nexp) - 1
    top = jnp.finfo(jnp.float8_e4m3fn).maxexp - 1
    exponent = jnp.where(finite, jnp.clip(biased - (limits.maxexp - 1) - top, -127, 127), 0)
    return exponent, jnp.where(finite, exponent + 127, 0xFF).astype(jnp.uint32)


def e8m0_exponents(scales: jax.Array) -> tuple[jax.Array, jax.Array]:
    """E8M0 `scales` as their powers' exponents (int32: a byte less 127, `0x00`'s -127 too) and the mask of
    the NaN byte `0xFF`, as `MxFp8.decoded` applies them."""
    held = jax.lax.bitcast_convert_type(scales, jnp.uint8).astype(jnp.int32)
    return held - 127, held == 0xFF


def scale_checked(scale_shape: tuple[int, ...], weights_shape: tuple[int, ...]) -> None:
    """Validate that `scale_shape` satisfies the single unambiguous broadcast contract for a scaled packed
    matrix (`TernaryWeights`) of `weights_shape` (`[depth, width]` or `[groups, depth, width]`): scalar
    `()`/`(1,)`, per-column `(width,)` or `(1, width)` / `(1, 1, width)`, or grouped per-group
    `(groups, 1, 1)` / `(groups, 1, width)`."""
    if len(weights_shape) not in (2, 3):
        raise ValueError(f"a scaled packed matrix is 2D [depth, width] or 3D [groups, depth, width], got "
                         f"{weights_shape}")
    width = weights_shape[-1]
    if len(weights_shape) == 2:
        allowed = {(), (1,), (width,), (1, width)}
    else:
        groups = weights_shape[0]
        allowed = {(), (1,), (width,), (1, 1, width), (groups, 1, 1), (groups, 1, width)}
    if scale_shape not in allowed:
        raise ValueError(f"scale shape {scale_shape} is invalid for packed weights {weights_shape}; "
                         f"expected one of {sorted(allowed)}")

def scale_factor(scale: jax.Array, sizes: jax.Array, count: int, weights_shape: tuple[int, ...],
                 dense: bool) -> jax.Array:
    """Broadcast a scaled packed matrix's `scale` to match `[count, width]` output rows under
    `scale_checked`: a bank's scale one a group read at each of its group's rows by the one group-to-row
    mapping (`axes.at_rows`, placed where an Explicit axis splits the experts)."""
    from dew.nn.kernels import axes

    scale_checked(scale.shape, weights_shape)
    if scale.ndim == 0 or scale.shape == (1,) or dense:
        return scale
    if scale.ndim == 1:
        return scale[None, :]
    if scale.shape[0] == 1:
        return scale[0]
    return axes.at_rows(scale[:, 0, :], (axes.GROUPS, 'columns'), sizes, count)


def _block_values(codes: jax.Array, scales: jax.Array, block: int, dtype) -> jax.Array:
    """Block-scaled codes' values in `dtype`: each code times its `block` depths' E4M3 scale, read by the one
    decode of a block scale's (`bits.scales_decoded`, row 8675), exact in float32 (an E2M1 code times an E4M3
    scale: 6 bits)."""
    held = bits.scales_decoded(jax.lax.bitcast_convert_type(scales, jnp.uint8))
    return codes.astype(dtype) * jnp.repeat(held.astype(dtype), block, axis=-1)


def nvfp4_values(codes: jax.Array, scales: jax.Array, *, tiled: bool, dtype=jnp.float32) -> jax.Array:
    """NVFP4 codes' block-scaled values, their tensor's scale apart: each code, a float4 one (`[..., depth]`)
    or two a byte (`[..., depth / 2]` uint8, the even depth's in its low nibble, as `NvFp4Block.packed`
    reads them), times its sixteen depths' E4M3 scale (`scales`, in rows or in their tiles where `tiled`),
    exactly, in `dtype` (`_block_values`): the one decode `NvFp4Block.decoded` and the native products'
    meaning (`dew._rime.composites.gemm`) take."""
    if codes.dtype == jnp.uint8:
        codes = jax.lax.bitcast_convert_type(codes, jnp.float4_e2m1fn).reshape(*codes.shape[:-1], -1)
    if tiled:
        *_, rows, depth = codes.shape
        scales = scales_in_rows(scales, (rows, depth // formats_of.NVFP4.depth))
    return _block_values(codes, scales, formats_of.NVFP4.depth, dtype)


def live_rows(x, live):
    """Read the same prefix for the whole-tensor scale and the values it quantizes."""
    if live is None:
        return x
    return jnp.where((jnp.arange(x.shape[-2], dtype=jnp.int32) < live)[:, None], x, 0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NvFp4Block:
    """An NVFP4 operand as Blackwell's block-scaled tensor cores read it (row 4519's NVFP4 arm): `codes`
    float4_e2m1fn `[..., depth]`, the depth K-major (last), each sixteen depths' E4M3 scale (`scales`,
    `[..., depth / 16]`) and the tensor's fp32 `scale`: each value its code times its block's scale times
    the tensor's (`NvFp4`'s values, laid as the products read them). Rows `[rows, depth]` or a grouped
    product's matrices `[groups, width, depth]`. `tiled`: its scales in their block-scale tiles, as
    `MxFp8.tiled`'s."""

    codes: jax.Array
    scales: jax.Array
    scale: jax.Array
    tiled: bool = _tiles_field()

    @classmethod
    @whole_first
    def quantized(cls, x: jax.Array, tensor_scale: jax.Array | None = None, *, transpose: bool = False,
                  live: jax.Array | None = None, tiled: bool = False,
                  slices: tuple[int, ...] = ()) -> "NvFp4Block":
        """Apply the tensor scale and the sixteen-value E4M3 block scales in source layout.
        Only the codes and scales a transposed product reads change orientation. `live`, an int32 scalar:
        the rows (the last axis but one) from it on read as zeros, a tensor scale of `x`'s own too. `tiled`,
        its scales written in their block-scale tiles (`MxFp8.quantized`'s). `slices` selects each
        block's quantization (zero) or a successive residual's (one onward) in contraction order.
        All slices share the tensor scale and each takes its own block scale."""
        from dew.nn import derivative_kinds
        from dew.nn.derivatives import marked

        # One stated span whichever route runs (`derivative_kinds.Quantized`), a product's epilogue to fuse.
        kind = derivative_kinds.Quantized("nvfp4", formats_of.NVFP4.depth, transpose,
                                          scaled=tensor_scale is not None, masked=live is not None,
                                          tiled=tiled, slices=slices)
        if cls is NvFp4Block:
            fn = functools.partial(_nvfp4_quantize, transpose=transpose, tiled=tiled, slices=slices)
        else:
            def fn(x, tensor_scale, live):
                return _nvfp4_quantize_as(cls, x, tensor_scale, live, transpose=transpose, tiled=tiled,
                                          slices=slices)
        return marked(kind, fn)(jnp.asarray(x), tensor_scale, live)

    @classmethod
    def encoded(cls, codes: jax.Array, scales: jax.Array, scale: jax.Array) -> "NvFp4Block":
        """An operand of E2M1 `codes` one a byte (uint8 codes of `bits.nvfp4_coded`'s rule, as a GEMM
        epilogue stores them: `quantized.QuantizedRows`), its block `scales` and tensor `scale`: each code's
        value as float4, which XLA packs two a byte (row 12721; packed 4-bit stores of its own, row 12743);
        its tensor scale one scalar (`bits.nvfp4_given_scale`)."""
        return cls(_e2m1_values(codes).astype(jnp.float4_e2m1fn), scales, bits.nvfp4_given_scale(scale))

    @classmethod
    def packed(cls, codes: jax.Array, scales: jax.Array, scale: jax.Array, *, tiled: bool = False
               ) -> "NvFp4Block":
        """An operand of E2M1 `codes` two a byte (`[..., depth / 2]` uint8, the even depth's in its low
        nibble, as a GEMM epilogue stores them packed: `quantized.Form`'s `packed`, row 12743), its block
        `scales` (in their tiles where `tiled`) and tensor `scale` (one scalar, `bits.nvfp4_given_scale`):
        the bytes read as the float4 codes they hold, no pass over them."""
        values = jax.lax.bitcast_convert_type(codes, jnp.float4_e2m1fn)
        return cls(values.reshape(*codes.shape[:-1], -1), scales, bits.nvfp4_given_scale(scale), tiled)

    @classmethod
    def of(cls, matrix: NvFp4) -> "NvFp4Block":
        """A stored NVFP4 matrix (`NvFp4`, `[depth, width]`, its codes in their natural order)
        as the block-scaled products read it: `[1, width, depth]`, its depths in their own order, once its
        form is this Dew's (`NvFp4.admitted`) and its tensor scale one a matrix (a block product's scalar,
        `bits.nvfp4_given_scale`; a columned one's columns are W4A16's, `gemm.nvfp4_product`)."""
        matrix.admitted()
        if matrix.columned:
            raise ValueError("a block-scaled NVFP4 product takes one tensor scale a matrix, not one a column")
        return cls(matrix.codes().T.astype(jnp.float4_e2m1fn)[None], jnp.asarray(matrix.block_scales)[None],
                   jnp.asarray(matrix.scale))

    def decoded(self, dtype=jnp.float32) -> jax.Array:
        """Its block-scaled values, exactly, in `dtype` (`[..., depth]`, float32 or a float64 truth's): each
        code times its block's scale, the tensor's apart (`scale`)."""
        return nvfp4_values(self.codes, self.scales, tiled=self.tiled, dtype=dtype)


TERNARY_STAGE = TERNARY_GROUP
"""Depth unit of 2-bit packed BitNet b1.58 ternary weights (`TernaryWeights`, 256 depths = 16 words)."""

def ternary_staged_rows(depth: int) -> np.ndarray:
    """Depth permutation for `TernaryWeights` (`ternary_staged_depth`): word `w` (`0..15`) of each
    256-depth group holds 16 2-bit codes at depths `16 * code + w` (row 1464)."""
    return _staged_rows(depth, TERNARY_GROUP, 2, ternary_staged_depth, "ternary weight")


def ternary_form_version() -> bytes:
    """8-byte digest identifying the BitNet b1.58 2-bit ternary staging layout (`TernaryWeights`)."""
    return form_version(b"ternary-b158-v1\x00".hex(), ternary_staged_rows(TERNARY_STAGE))


TERNARY_FORM = ternary_form_version()
"""This Dew's ternary encoding's digest (`ternary_form_version`), every `TernaryWeights`' form."""


def ternary_packed(codes: jax.Array) -> jax.Array:
    """Pack 2-bit ternary `codes` (`[..., n]` uint32, 0->0, 1->+1, 2->-1) 16 per uint32 word."""
    grouped = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 16, 16)
    shifts = jnp.arange(16, dtype=jnp.uint32) * jnp.uint32(2)
    return jnp.sum((grouped & jnp.uint32(3)) << shifts, axis=-1, dtype=jnp.uint32)


def ternary_code_value(code2: jax.Array, dtype=jnp.float32) -> jax.Array:
    """Decode 2-bit BitNet b1.58 code (`0 -> 0`, `1 -> +1`, `2 -> -1`, `3 -> 0`) to `dtype`."""
    nz = (code2 ^ (code2 >> jnp.uint32(1))) & jnp.uint32(1)
    neg = (code2 >> jnp.uint32(1)) & nz
    f32_bits = (neg << jnp.uint32(31)) | (nz * jnp.uint32(0x3F800000))
    return jax.lax.bitcast_convert_type(f32_bits, jnp.float32).astype(dtype)


def ternary_word_codes(words: jax.Array, dtype=jnp.float32, *, axis: int) -> jax.Array:
    """Each 2-bit packed ternary word's sixteen codes (`words` uint32 of any shape) along a new axis of the
    result at `axis` (at least 0), in `dtype`, each made where its reader lays it (`_unstaged`)."""
    shifts = 2 * jnp.arange(16, dtype=jnp.uint32).reshape(16, *(1,) * (words.ndim - axis))
    return ternary_code_value((jnp.expand_dims(words, axis) >> shifts) & jnp.uint32(3), dtype)


def column_axes[Axis](axes: Sequence[Axis]) -> tuple[Axis | None, ...]:
    """A depth permutation is local to a column. Keep its packed
    row whole and retain every leading bank and stack axis.
    """
    return (*axes[:-2], axes[-1], None)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TernaryWeights(_Packed):
    """BitNet b1.58 ternary weight matrix `[..., depth, width]` packed 16 2-bit codes per `uint32` word in
    staged depth order (`ternary_staged_rows`, row 1464): `words` `[..., width, depth // 16]` uint32,
    absmean/per-column/per-group `scale` fp32, and `form` digest (`_form_field`)."""
    words: jax.Array | np.ndarray
    scale: jax.Array | np.ndarray
    form: bytes = _form_field(TERNARY_FORM)
    fmt: str = dataclasses.field(metadata={"static": True}, default="ternary")
    FORM_OF: ClassVar[bytes] = TERNARY_FORM
    FACTORY: ClassVar[str] = "TernaryWeights.of"

    @classmethod
    def of(cls, weights: jax.Array | np.ndarray, *,
           scale: jax.Array | np.ndarray | float | None = None) -> "TernaryWeights":
        """Quantize `weights` (`[..., depth, width]`, `depth % 256 == 0`) to BitNet b1.58 `{-1, 0, +1}`
        under absmean `scale` (computed automatically when None) and pack into staged `uint32` words."""
        source = jnp.asarray(weights, jnp.float32)
        if source.ndim not in (2, 3) or source.shape[-2] % TERNARY_STAGE != 0:
            raise ValueError(
                f"TernaryWeights expects 2D/3D with depth divisible by {TERNARY_STAGE}, got {source.shape}")
        if scale is None:
            if source.size == 0:
                scale_shape = source.shape[:-2] + ((1, 1) if source.ndim == 3 else ())
                scale_arr = jnp.full(scale_shape, jnp.float32(1e-5))
            else:
                abs_w = jnp.abs(source)
                peak = jnp.max(abs_w, axis=(-2, -1), keepdims=(source.ndim == 3))
                safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
                absmean = peak * jnp.mean(abs_w / safe_peak, axis=(-2, -1), keepdims=(source.ndim == 3))
                scale_arr = jnp.maximum(absmean, jnp.float32(1e-5))
        else:
            scale_arr = jnp.asarray(scale, jnp.float32)
        scale_checked(scale_arr.shape, source.shape)
        quantized = jnp.clip(jnp.round(source / jnp.where(scale_arr > 0, scale_arr, jnp.float32(1.0))),
                             -1.0, 1.0)
        codes = jnp.where(quantized > 0, jnp.uint32(1),
                          jnp.where(quantized < 0, jnp.uint32(2), jnp.uint32(0)))
        staged = codes[..., ternary_staged_rows(source.shape[-2]), :]
        packed_words = ternary_packed(jnp.swapaxes(staged, -1, -2))
        return cls(packed_words, scale_arr)

    @property
    def shape(self) -> tuple[int, ...]:
        *groups, width, words = self.words.shape
        return (*groups, 16 * words, width)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        """The scale broadcasts over the decoded matrix. Only its non-singleton
        dimensions follow the corresponding axes of that matrix.
        """
        shape = self.scale.shape
        scale = tuple(name if extent != 1 else None
                      for name, extent in zip(axes[len(axes) - len(shape):], shape, strict=True))
        return {"words": column_axes(axes), "scale": scale}

    def checked(self) -> "TernaryWeights":
        """Itself, its form this Dew's encoder's (`_Packed.checked`) and its scale's shape its words'."""
        super().checked()
        scale_checked(jnp.shape(self.scale), self.shape)
        return self

    def columns(self, spans: Sequence[tuple[int, int]]) -> "TernaryWeights":
        """Its output columns in `spans` (`[start, end)` each, side by side) as a matrix of their own, a
        bank's each of its matrices': each column's codes (`words`, its width's axis), its scale's columns
        where it is one a column (`scale_checked`'s `[width]`, `[1, width]`, a bank's `[1, 1, width]` and
        `[groups, 1, width]`), else its own whole (one a matrix or a group, an absmean over the whole matrix
        never taken again), its form its own. Each column's codes are its own alone, so the product of it is
        those columns of its own product, exactly (row 15047)."""
        *groups, _, width = self.shape
        # The forms `scale_checked` reads as one a column (a bank's leading its groups or one), no other.
        columned = {(width,), (1, width)} if not groups else {(width,), (1, 1, width), (*groups, 1, width)}
        held = tuple(jnp.shape(self.scale))
        scale = columns_of(self.scale, spans, -1) if held in columned and width != 1 else self.scale
        return dataclasses.replace(self, words=columns_of(self.words, spans, -2), scale=scale)

    def unscaled(self, dtype=jnp.bfloat16) -> jax.Array:
        """Decode packed `words` (`[..., width, depth // 16]`) back to `[..., depth, width]` ternary
        `{-1, 0, +1}` in `dtype` (`stage_values`' codes turned)."""
        return jnp.swapaxes(self._codes(dtype), -1, -2)

    def stage_values(self) -> jax.Array:
        """Its codes unscaled in bfloat16 as its words lie (`[..., width, depth]`, K-major), decoded in one
        pass (`_codes`), which a product reads transposed (`gemm.decoded_product`), its scale its product's
        factor."""
        return self._codes(jnp.bfloat16)

    def _codes(self, dtype) -> jax.Array:
        """Its codes `{-1, 0, +1}` in `dtype` as its words lie (`[..., width, depth]`): each matrix's made in
        the depths' own order where each group lies (`_unstaged`), as each code is decoded."""
        words = jnp.asarray(self.words)
        *batches, width, wdepth = words.shape
        depth = 16 * wdepth
        batch = math.prod(batches)
        if batch == 0 or width == 0 or wdepth == 0:
            return jnp.zeros((*batches, width, depth), dtype)
        flat = words.reshape(batch, width, wdepth)
        decoded = jax.vmap(lambda w: _unstaged(w, functools.partial(ternary_word_codes, dtype=dtype),
                                               TERNARY_GROUP, 2, ternary_staged_depth,
                                               "ternary weight"))(flat)
        return decoded.reshape(*batches, width, depth)

    def decoded(self, dtype=jnp.bfloat16) -> jax.Array:
        """Decode the packed values in `dtype`: each code times its scale."""
        scale_checked(jnp.shape(self.scale), self.shape)
        dtype = jax.dtypes.canonicalize_dtype(dtype)
        return _ternary_arithmetic(dtype, self.unscaled(jnp.float32), jnp.asarray(self.scale))


def _ternary_arithmetic(dtype, codes, scale):
    wide = at_least_fp32(dtype)
    return (codes.astype(wide) * scale.astype(wide)).astype(dtype)


def window_byte_rows(depth: int, layout: WindowLayout = WINDOW) -> np.ndarray:
    """The depth each byte of a `Bf16Window`'s staged byte plane holds (`WindowLayout.byte_depth`)."""
    return _staged_rows(depth, layout.byte_block, 8, layout.byte_depth, "bfloat16 window")


def window_nibble_rows(depth: int, layout: WindowLayout = WINDOW) -> np.ndarray:
    """The depth each nibble of a `Bf16Window`'s staged offset plane holds (`WindowLayout.nibble_depth`)."""
    return _staged_rows(depth, layout.group, 4, layout.nibble_depth, "bfloat16 window")


def window_form_version(layout: WindowLayout = WINDOW) -> bytes:
    """The 8-byte digest of the `Bf16Window` encoding at `layout`: this Dew's served layout's the digest its
    windows have always stored (its encoder's name, `bf16-window-v2`, and both planes' staged orders), so
    every saved window restores; another layout's folds its stored fields in too
    (`WindowLayout.fingerprint`, its meta's words among them), so its encoding reads as another's."""
    order = np.concatenate([window_byte_rows(layout.group, layout), window_nibble_rows(layout.group, layout)])
    if layout == WINDOW:
        return form_version(b"bf16-window-v2\x00".hex(), order)
    return form_version(b"bf16-window-v3".hex() + layout.fingerprint().hex(), order)


WINDOW_FORM = window_form_version()
"""This Dew's served window encoding's digest (`window_form_version` at `WINDOW`), every
`Bf16Window`'s form."""


def window_planes(weights: jax.Array | np.ndarray, layout: WindowLayout = WINDOW, *,
                  site: str = "a matrix") -> tuple[np.ndarray, np.ndarray]:
    """The `Bf16Window` codec's planes of `weights` (`[..., depth, width]` bfloat16, `depth` whole
    `layout.group`s) at `layout` (this Dew's, the one served; another's a geometry's witness, which its
    `window_weights` is given): its words and its meta, each
    group's base its largest normal exponent less 14; refused where a group of `site`'s holds more than
    `layout.escapes` nonzeros below its window."""
    source = np.asarray(weights)
    group = layout.group
    if source.dtype != np.dtype(jnp.bfloat16) or source.ndim not in (2, 3) or source.shape[-2] % group:
        raise ValueError(f"a bfloat16 window encodes a 2D/3D bfloat16 matrix of whole {group}-deep "
                         f"groups, not {site}'s {source.dtype} {source.shape}")
    *lead, depth, width = source.shape
    held = np.swapaxes(source.view(np.uint16).astype(np.uint32), -1, -2)
    grouped = held.reshape(*lead, width, depth // group, group)
    # Its exponents signed: a group whose largest is below the window's binades floors its base at 1.
    sign, exponent, mantissa = grouped >> 15, ((grouped >> 7) & 0xFF).astype(np.int32), grouped & 0x7F
    zero = (grouped & 0x7FFF) == 0
    normal = exponent > 0
    base = np.maximum(np.where(normal, exponent, 0).max(-1, keepdims=True) - (layout.binades - 1), 1)
    window = normal & (exponent >= base)
    escape = ~zero & ~window
    count = escape.sum(-1)
    if (count > layout.escapes).any():
        column, at = np.argwhere(count > layout.escapes)[0][-2:]
        raise ValueError(f"{site}'s column {column}, depths {at * group} to {(at + 1) * group}, holds "
                         f"{count.max()} weights below its window of {layout.binades} binades, past "
                         f"the {layout.escapes} exact escapes a group stores: serve it as its bfloat16 "
                         "weights")
    slot = np.cumsum(escape, axis=-1) * escape
    byte = np.where(escape, slot, (sign << 7) | np.where(window, mantissa, 0))
    offset = np.where(window, exponent - base + 1, 0)
    table = np.zeros((*grouped.shape[:-1], layout.escapes), np.uint32)
    found = np.nonzero(escape)
    table[(*found[:-1], slot[found] - 1)] = grouped[found]
    # Each meta word where the layout places it: the base, the escapes two a word, the rest zero.
    meta = np.zeros((*grouped.shape[:-1], layout.meta_words), np.uint32)
    meta[..., layout.base_word] = base[..., 0]
    for pair, word in enumerate(layout.escape_words):
        meta[..., word] = table[..., 2 * pair] | table[..., 2 * pair + 1] << 16
    bytes_ = byte.reshape(*lead, width, depth)[..., window_byte_rows(depth, layout)]
    nibbles = offset.reshape(*lead, width, depth)[..., window_nibble_rows(depth, layout)]
    low = (bytes_.reshape(*lead, width, depth // 4, 4) << (8 * np.arange(4, dtype=np.uint32))).sum(
        -1, dtype=np.uint32)
    offsets = (nibbles.reshape(*lead, width, depth // 8, 8) << (4 * np.arange(8, dtype=np.uint32))).sum(
        -1, dtype=np.uint32)
    groups = depth // group
    words = np.concatenate([low.reshape(*lead, width, groups, layout.byte_words),
                            offsets.reshape(*lead, width, groups, layout.words - layout.byte_words)],
                           axis=-1)
    return (words.reshape(*lead, width, groups * layout.words),
            meta.reshape(*lead, width, groups * layout.meta_words))


def window_weights(words, meta, dtype=jnp.bfloat16,
                   layout: WindowLayout = WINDOW) -> jax.Array:
    """The `Bf16Window` codec's matrix `[..., depth, width]` in `dtype` from its planes at `layout`
    (`window_planes`'): its weights as they lie (`window_values`) turned depth-major."""
    return jnp.swapaxes(window_values(words, meta, layout), -1, -2).astype(dtype)


def window_values(words, meta, layout: WindowLayout = WINDOW) -> jax.Array:
    """The `Bf16Window` codec's weights in bfloat16 as its planes lie (`[..., width, depth]`, K-major), each
    weight its stored bits again, a bit operation a weight, traced or not, each plane's words unpacked into
    its depths' order by shifts and reshapes alone (`WindowLayout.unpacked`). It reads no index: a gather by
    the planes' staged orders, the decode before it, read an index a weight beside two uint32 planes the
    matrix's size, and ran far behind their bfloat16 product on an A100 for Qwen3-4B's gate and up
    projections (row 13647)."""
    words, meta = (jnp.asarray(plane, jnp.uint32) for plane in (words, meta))
    *lead, width, count = words.shape
    groups = count // layout.words
    grouped_shape = (*lead, width, groups)
    grouped = words.reshape(*grouped_shape, layout.words)
    byte = layout.unpacked(grouped[..., :layout.byte_words], 8)
    offset = layout.unpacked(grouped[..., layout.byte_words:], 4)
    words4 = meta.reshape(*grouped_shape, layout.meta_words)
    held = window_bits(byte, offset, words4[..., layout.base_word, None],
                       tuple(words4[..., word, None] for word in layout.escape_words))
    stored = held.astype(jnp.uint16).reshape(*lead, width, groups * layout.group)
    return jax.lax.bitcast_convert_type(stored, jnp.bfloat16)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CodedRows:
    """A lookup table held as its rows' codes: `codes` `[..., D]` float8_e4m3fn, each row beside its float32
    scale in `scales` `[..., 1]`, the row its codes times its scale (`dew.quantization.frozen_storage`: one
    E4M3 block a row, `fake_quant.fp8_block_cast`): a frozen table's storage, which a lookup reads by its
    rows and decodes there (`dew.nn.host_memory.rows_at`), a host table's codes and scales alone crossing
    (row 19339)."""

    codes: jax.Array | np.ndarray
    scales: jax.Array | np.ndarray

    @property
    def shape(self) -> tuple[int, ...]:
        """The table's shape, its codes'."""
        return tuple(self.codes.shape)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        """Every code of a row uses its one scale."""
        return {"codes": tuple(axes), "scales": (*axes[:-1], None)}

    def decoded(self) -> jax.Array:
        """The table in float32: each code times its row's scale."""
        return jnp.asarray(self.codes, jnp.float32) * jnp.asarray(self.scales, jnp.float32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Bf16Window(_Packed):
    """A frozen bfloat16 matrix `[..., depth, width]` stored lossless in 13 bits a weight (row 5387): each
    column's `WINDOW.group` depths share a base exponent `b`, each weight its sign, its 7 mantissa bits
    and a 4-bit offset `1..15` of its exponent from `b - 1`; offset 0 is a signed zero where its mantissa bits
    are, else the index `1..4` of the group's exact escape (`WindowLayout.escapes`: a nonzero below the
    window). Its geometry is `WINDOW`'s alone (`WindowLayout`, row 13707). K-major, each group's
    48 words a column in the order a stage decodes them a lane at a time (`words`, `[..., width, 3 * depth //
    8]` uint32): its bytes (sign and mantissa, or an escape's index), 32 words in two 64-deep blocks of 16
    (`WindowLayout.byte_depth`), then its nibbles, 16 words (`WindowLayout.nibble_depth`); `meta` each group's
    four words `[..., width, depth // 32]` uint32 (its base, its escapes' bits two a word, a zero word);
    `form` its encoder's digest (`_form_field`). Decoded, every weight is its bits again, signed zeros,
    subnormals, infinities and NaNs among them (`decoded`, `window_bits`)."""

    words: jax.Array | np.ndarray
    meta: jax.Array | np.ndarray
    form: bytes = _form_field(WINDOW_FORM)
    fmt: str = dataclasses.field(metadata={"static": True}, default="window")
    FORM_OF: ClassVar[bytes] = WINDOW_FORM
    FACTORY: ClassVar[str] = "Bf16Window.of"

    @classmethod
    def of(cls, weights: jax.Array | np.ndarray, *, site: str = "a matrix") -> "Bf16Window":
        """`weights` (`[..., depth, width]` bfloat16, `depth` whole `WINDOW.group`s) encoded on the
        host at this Dew's layout (`window_planes`), each group's base its largest normal exponent less 14;
        refused where a group of `site`'s holds more than `WindowLayout.escapes` nonzeros below its window (a
        heavy tail no window of 15 binades holds), its weights then served as they are."""
        return cls(*window_planes(weights, site=site))

    @property
    def shape(self) -> tuple[int, ...]:
        *lead, width, words = jnp.shape(self.words)
        return (*lead, words // WINDOW.words * WINDOW.group, width)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        """Words and exponent metadata both travel with their column."""
        planes = column_axes(axes)
        return {"words": planes, "meta": planes}


    def decoded(self, dtype=jnp.bfloat16) -> jax.Array:
        """The matrix `[..., depth, width]` in `dtype`, each weight its stored bits again (a bit operation a
        weight, traced or not, `window_weights`): its base and offset's exponent beside its sign and
        mantissa, a signed zero, or its group's escape."""
        return window_weights(self.words, self.meta, dtype)

    def stage_values(self) -> jax.Array:
        """Its weights in bfloat16 as its words lie (`[..., width, depth]`, K-major, `window_values`), which
        a product reads transposed (`gemm.decoded_product`)."""
        return window_values(self.words, self.meta)


def window_bits(byte: jax.Array, offset: jax.Array, base: jax.Array, escape_words: tuple) -> jax.Array:
    """Each `Bf16Window` weight's bfloat16 bits (a uint32's low 16 bits, its high half unread) from its
    stored byte (sign and mantissa, or an escape's index), its 4-bit offset, its group's base and its group's
    two escape words (`WindowLayout.escape_words`: escapes one to four, two a word, low half first; each
    broadcast against the weights): the one decode a matrix decoded whole (`Bf16Window.decoded`) and a
    stage decoded a lane at a time (`packed`'s window lanes) read, in integer operations alone (escape `i`
    its word's half by a select and a shift, no gather)."""
    mantissa, signed = byte & 0x7F, (byte & 0x80) << 8
    coded = signed | ((base + offset - 1) << 7) | mantissa
    low, high = escape_words
    escaped = jnp.where(mantissa <= 2, low, high) >> (((mantissa - 1) & 1) << 4)
    return jnp.where(offset > 0, coded, jnp.where(mantissa > 0, escaped, signed))


MXFP8_BANK_FORM = hashlib.sha256(b"dew:mxfp8-bank:v1:e4m3fn:e8m0fnu:k-major:32").digest()[:8]
"""The 8-byte form digest of a prepacked serving `MxFp8Bank`."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MxFp8Bank(_Packed):
    """Prepacked OCP MXFP8 expert weight bank (`[..., depth, width]` stored K-major as `codes`
    `[..., width, depth]` float8_e4m3fn and untiled `scales` `[..., width, depth // 32]` float8_e8m0fnu):
    1.03125 bytes/param, quantized once before serving (`dew.quantization.mxfp8_experts`) or read from a
    checkpoint that stores it so (`dew.interop.quantized_loads.packed_banks`), and consumed directly by
    Rime's GEMM reading its planes where they lie (`gemm.PackedCase.packed`), never decoded a step."""

    codes: jax.Array | np.ndarray
    scales: jax.Array | np.ndarray
    form: bytes = _form_field(MXFP8_BANK_FORM)
    FORM_OF: ClassVar[bytes] = MXFP8_BANK_FORM
    FACTORY: ClassVar[str] = "MxFp8Bank.of"

    @property
    def shape(self) -> tuple[int, ...]:
        *leading, width, depth = self.codes.shape
        return (*leading, depth, width)

    def checked(self) -> "MxFp8Bank":
        super().checked()
        if jnp.dtype(self.codes.dtype) != jnp.dtype(jnp.float8_e4m3fn):
            raise ValueError(f"an MxFp8Bank codes dtype must be float8_e4m3fn, got {self.codes.dtype}")
        if jnp.dtype(self.scales.dtype) != jnp.dtype(jnp.float8_e8m0fnu):
            raise ValueError(f"an MxFp8Bank scales dtype must be float8_e8m0fnu, got {self.scales.dtype}")
        *leading, width, depth = jnp.shape(self.codes)
        if depth % formats_of.MXFP8.depth != 0:
            raise ValueError(
                f"an MxFp8Bank depth must be a multiple of {formats_of.MXFP8.depth}, got {depth}",
            )
        expected_scales = (*leading, width, depth // formats_of.MXFP8.depth)
        if tuple(jnp.shape(self.scales)) != expected_scales:
            raise ValueError(
                f"an MxFp8Bank scales shape must be {expected_scales}, got {jnp.shape(self.scales)}",
            )
        return self

    @classmethod
    def of(cls, weights: jax.Array | np.ndarray) -> "MxFp8Bank":
        """Quantize `[..., depth, width]` floating weights once into K-major OCP MXFP8 `codes` + `scales`."""
        depth = weights.shape[-2]
        if depth % formats_of.MXFP8.depth != 0:
            raise ValueError(
                f"MxFp8Bank.of requires depth divisible by {formats_of.MXFP8.depth}, got {depth}",
            )
        host = isinstance(weights, np.ndarray)
        mx = MxFp8.quantized(jnp.asarray(weights), transpose=True, tiled=False)
        if host:
            return cls(np.asarray(mx.codes), np.asarray(mx.scales))
        return cls(mx.codes, mx.scales)

    def decoded(self, dtype=jnp.bfloat16) -> jax.Array:
        """Decode K-major codes and scales back to `[..., depth, width]` in `dtype`."""
        return MxFp8(jnp.asarray(self.codes), jnp.asarray(self.scales)).decoded(dtype).swapaxes(-1, -2)

    def stage_values(self) -> jax.Array:
        """Its values in bfloat16 as its codes lie (`[..., width, depth]`, K-major): each E4M3 code times its
        block's E8M0 scale, exact, as Rime's read forms it, which a product reads transposed
        (`gemm.decoded_matrix`)."""
        return MxFp8(jnp.asarray(self.codes), jnp.asarray(self.scales)).decoded(jnp.bfloat16)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        *leading, depth, width = axes
        return {"codes": (*leading, width, depth), "scales": (*leading, width, depth)}

    def layer(self, index: jax.Array, groups: int | None = None) -> "MxFp8Bank":
        return MxFp8Bank(
            jax.lax.dynamic_index_in_dim(jnp.asarray(self.codes), index, keepdims=False)[:groups],
            jax.lax.dynamic_index_in_dim(jnp.asarray(self.scales), index, keepdims=False)[:groups],
            form=self.form,
        )


FP8_BANK_FORM = hashlib.sha256(b"dew:fp8-bank:v1:e4m3fn:fp32:k-major:128").digest()[:8]
"""The 8-byte form digest of an `Fp8Bank`."""

STEP = formats_of.SCALE_DEPTH
"""The inputs an FP8 release's block scale covers along a column (`product.SCALE_DEPTH`): one 128-deep step
of its product."""


def fp8_share_steps(share: int) -> int:
    """The 128-deep steps a device's `share` of an FP8 release's depth spans, laid where it lies in them: its
    own where it is whole steps, else as many as the share starting farthest into a step spans, shares
    starting a multiple of `gcd(share, 128)` into one (`Fp8Bank.laid`, `coded_rows.fp8_share`)."""
    if not share % STEP:
        return share // STEP
    return -(-(share + STEP - math.gcd(share, STEP)) // STEP)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Fp8Bank(_Packed):
    """An FP8 release's weight as it stores it (DeepSeek V3's form: E4M3 codes in blocks 128 inputs deep, each
    under an fp32 scale), `[..., depth, width]` held K-major: `codes` `[..., width, depth]` float8_e4m3fn, the
    stored tensor, and `scales` `[..., ceil(depth / 128), width]` fp32, a block's at each of its columns, as
    the blockwise FP8 product reads them (`gemm.blockwise_fp8_product`). Its products read rows rounded to
    FP8 (`coded_rows.fp8_bank_product`), each 128-deep step's fp32 sum scaled apart; one of rows left as they
    are decodes it. Placed for devices that split its depth inside its steps, it lies launch-ready for them
    (`laid`), and reads as it lies whole wherever a reader takes it whole (`unlaid`)."""

    codes: jax.Array | np.ndarray
    scales: jax.Array | np.ndarray
    form: bytes = _form_field(FP8_BANK_FORM)
    laid: tuple[int, int] | None = dataclasses.field(default=None,
                                                     metadata={"static": True, "stored": False})
    """`(shares, depth)` where its planes lie launch-ready for `shares` devices splitting its `depth` evenly
    (`laid_over`): each device's slice of the codes its share laid where it lies in the 128-deep steps it
    spans (`fp8_share_steps`), zeros beside it, and of the scales those steps', as each device's product reads
    them (`coded_rows.fp8_share`, row 21502); None where they lie whole. A placement's, never stored: a
    checkpoint holds the bank whole (`stored`)."""
    FORM_OF: ClassVar[bytes] = FP8_BANK_FORM
    FACTORY: ClassVar[str] = "a source's FP8 blocks"

    @property
    def shape(self) -> tuple[int, ...]:
        *leading, width, depth = self.codes.shape
        return (*leading, depth if self.laid is None else self.laid[1], width)

    def checked(self) -> "Fp8Bank":
        super().checked()
        self._planes_checked((jnp.dtype(self.codes.dtype), jnp.dtype(self.scales.dtype)))
        return self

    def _planes_checked(self, dtypes: tuple[np.dtype, np.dtype] | None) -> None:
        """Refuse planes that are not the shapes it holds as it lies (`laid`), and where `dtypes` (its codes'
        and scales') are given, not float8_e4m3fn codes under float32 scales: read off their shapes alone,
        however each plane is held (a row read only as it is read, a run's rows still to stack)."""
        *leading, width, held = np.shape(self.codes)
        shares, depth = (1, held) if self.laid is None else self.laid
        steps = -(-depth // STEP) if self.laid is None else fp8_share_steps(depth // shares)
        lies = held == (depth if self.laid is None else shares * steps * STEP)
        scales = tuple(np.shape(self.scales))
        if not lies or scales != (*leading, shares * steps, width) or dtypes not in (
                None, (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float32))):
            raise ValueError(f"an Fp8Bank {depth} deep laid {self.laid} holds float8_e4m3fn codes under "
                             f"float32 scales {(*leading, shares * steps, width)}, got "
                             f"{np.shape(self.codes)} codes and {scales} scales"
                             + ("" if dtypes is None else f" of {dtypes}"))

    def admitted(self) -> "Fp8Bank":
        """Itself checked as it lies whole (`unlaid`): what a product reading the whole bank reads."""
        return self.unlaid().checked()

    def lays(self, shares: int) -> bool:
        """Whether `shares` devices splitting its depth evenly read it laid (`laid_over`): each one's share
        no whole number of 128-deep steps, the bank lying whole."""
        return self.laid is None and shares > 1 and bool(self.shape[-2] // shares % STEP)

    def laid_over(self, shares: int) -> "Fp8Bank":
        """Itself laid launch-ready for `shares` devices splitting its depth evenly (`laid`), where each one's
        share is no whole number of 128-deep steps (`lays`); else, or laid already, itself. Static slices and
        zeros, on the host's arrays or the devices', of a bank checked whole first (`checked`): each share's
        steps' scales its own, a step past the last its depth holds the last share's launch positions
        alone, zero codes under a zero scale, never a step whose scale a bank short of its scales lacks
        (row 21777)."""
        if not self.lays(shares):
            return self
        depth = self.shape[-2]
        if depth % shares:
            raise ValueError(f"an Fp8Bank {depth} deep splits into no {shares} even shares")
        steps, xp = fp8_share_steps(depth // shares), np if isinstance(self.codes, np.ndarray) else jnp
        whole, scales = self.checked()._depth_whole(), []
        for start in range(0, depth, depth // shares):
            held = whole.scales[..., start // STEP:start // STEP + steps, :]
            scales.append(xp.pad(held, [(0, 0)] * (held.ndim - 2) + [(0, steps - held.shape[-2]), (0, 0)]))
        return dataclasses.replace(self, codes=_fp8_laid_depth(whole.codes, shares, depth),
                                   scales=xp.concatenate(scales, -2), laid=(shares, depth))

    def laid_where(self, shares: int, wheres: tuple[jax.sharding.Sharding, jax.sharding.Sharding] | None
                   ) -> "Fp8Bank":
        """Itself laid for `shares` (`laid_over`), its codes and scales placed by `wheres` where given (a
        placement's, or a served bank's that a reload or a restore reproduces, `placements`), in one program;
        laid where it lies else: the one laying of every bank a placement lays
        (`coded_rows.laid_fp8_shares`)."""
        if not self.lays(shares) or wheres is None or isinstance(self.codes, np.ndarray):
            return self.laid_over(shares)
        from dew.nn.kernels.options import program

        codes, scales = program(_fp8_laid_planes, static_argnums=(1,), out_shardings=wheres)(self, shares)
        return dataclasses.replace(self, codes=codes, scales=scales, laid=(shares, self.shape[-2]))

    def placements(self) -> tuple[jax.sharding.Sharding, jax.sharding.Sharding] | None:
        """Where its codes and its scales lie, each as its own placement states it (a device array's, a
        restore's asked shape's); None where either states none (a host array, a shape placed nowhere)."""
        codes, scales = (getattr(plane, "sharding", None) for plane in (self.codes, self.scales))
        if isinstance(codes, jax.sharding.Sharding) and isinstance(scales, jax.sharding.Sharding):
            return codes, scales
        return None

    def as_planes(self) -> "Fp8Bank":
        """Its planes as they lie, a bank as deep as its codes (`laid` none), of whole 128-deep steps where it
        is laid: whose product with rows laid alike, each device its share (`coded_rows.share_laid`), is its
        own, a split of them into whole steps reading them where they lie (row 21776)."""
        return self if self.laid is None else dataclasses.replace(self, laid=None)

    def whole_shapes(self) -> "Fp8Bank":
        """Itself as it lies whole (`unlaid`), its planes' shapes alone (`jax.ShapeDtypeStruct`), read off its
        statics and its planes' shapes and placements, never traced or moved, of the format's dtypes a laid
        bank holds (`checked`) however each plane is held (a row read only as it is read, a run's rows still
        to stack): its codes placed where the laid ones lie and its scales whole along the depth. What a
        reload's preflight checks a tree against (row 21774) and a restore asks a checkpoint for (row 21775),
        its laid planes checked first for the shapes its statics state (row 21819: a reload's plane short of a
        share's scales passed as the whole shapes its statics made, and its placement padded it with zeros);
        a bank lying whole as it is."""
        if self.laid is None:
            return self
        self._planes_checked(None)
        from dew.mesh import spec_partitions

        (*leading, width, _), depth = jnp.shape(self.codes), self.laid[1]
        placed, wheres = getattr(self.codes, "sharding", None), (None, None)
        if isinstance(placed, jax.sharding.NamedSharding):
            spec = spec_partitions(placed.spec, len(leading) + 2)
            wheres = (placed, jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(
                *spec[:-2], None, spec[-2]), memory_kind=placed.memory_kind))
        shapes = ((*leading, width, depth), (*leading, -(-depth // STEP), width))
        codes, scales = (jax.ShapeDtypeStruct(shape, dtype, sharding=where) for shape, dtype, where in zip(
            shapes, (jnp.float8_e4m3fn, jnp.float32), wheres, strict=True))
        return dataclasses.replace(self, codes=codes, scales=scales, laid=None)

    def whole(self) -> "Fp8Bank":
        """Itself as it lies whole (`unlaid`), its device planes placed where `whole_shapes` places them: the
        one whole placement of a laid bank, a checkpoint's record of it saved and asked back alike (row 21823:
        a save held its codes whole along an Explicit depth axis its restore asked split), and the one a bank
        laid for another placement is moved from (`coded_rows.laid_fp8_shares`)."""
        if self.laid is None:
            return self
        wheres, held = self.whole_shapes().placements(), self.unlaid()
        if wheres is None or isinstance(held.codes, np.ndarray):
            return held
        return dataclasses.replace(held, codes=jax.device_put(held.codes, wheres[0]),
                                   scales=jax.device_put(held.scales, wheres[1]))

    def _depth_whole(self) -> "Fp8Bank":
        """Itself with its planes' depth whole on every device where an Explicit axis splits it
        (`mesh.whole_along`), so a static slice or a gather along it reads its own values, a plane read
        only as it is read (`layer_names.StoredRow`, a reload's row of a run's bank) read first; as it lies
        else."""
        from dew.mesh import whole_along

        if isinstance(self.codes, np.ndarray) or isinstance(self.scales, np.ndarray):
            return self
        return dataclasses.replace(self, codes=whole_along(jnp.asarray(self.codes), -1),
                                   scales=whole_along(jnp.asarray(self.scales), -2))

    def unlaid(self) -> "Fp8Bank":
        """Itself as it lies whole: a laid bank's (`laid`) codes of each share where its share lies, and each
        step's scales of the share holding its first input, its planes checked as laid first (`checked`, row
        21777); any other itself."""
        if self.laid is None:
            return self
        shares, depth = self.laid
        share = depth // shares
        steps, xp = fp8_share_steps(share), np if isinstance(self.codes, np.ndarray) else jnp
        whole = self.checked()._depth_whole()
        codes = xp.concatenate([whole.codes[..., at * steps * STEP + at * share % STEP:][..., :share]
                                for at in range(shares)], -1)
        # Step `s`'s scale lies in the share `at` holding its first input, `s - first` steps into its own.
        held = [(step * STEP // share, step) for step in range(-(-depth // STEP))]
        index = np.asarray([at * steps + step - at * share // STEP for at, step in held], np.intp)
        return dataclasses.replace(self, codes=codes, scales=whole.scales[..., index, :], laid=None)

    def decoded(self, dtype=jnp.float32) -> jax.Array:
        """Its values `[..., depth, width]` in `dtype`: each code times its block's scale, rounded once."""
        return jnp.swapaxes(self._values(dtype), -1, -2)

    def stage_values(self) -> jax.Array:
        """Its values in bfloat16 as its codes lie (`[..., width, depth]`, K-major), rounded, which a product
        of rows no FP8 rounds reads transposed (`gemm.decoded_matrix`)."""
        return self._values(jnp.bfloat16)

    def _values(self, dtype) -> jax.Array:
        bank, wide = self.unlaid(), jnp.promote_types(dtype, jnp.float32)
        steps = jnp.repeat(jnp.asarray(bank.scales), STEP, axis=-2)
        by = jnp.swapaxes(steps, -1, -2)[..., :bank.codes.shape[-1]]
        return (jnp.asarray(bank.codes).astype(wide) * by.astype(wide)).astype(dtype)

    def leaf_axes(self, axes: Sequence[str | None]) -> dict[str, tuple[str | None, ...]]:
        *leading, depth, width = axes
        return {"codes": (*leading, width, depth), "scales": (*leading, depth, width)}

    def layer(self, index: jax.Array, groups: int | None = None) -> "Fp8Bank":
        codes, scales = (jax.lax.dynamic_index_in_dim(jnp.asarray(plane), index, keepdims=False)[:groups]
                         for plane in (self.codes, self.scales))
        return dataclasses.replace(self, codes=codes, scales=scales)


def _fp8_laid_depth(plane, shares: int, depth: int):
    """`plane` `[..., depth]` as an FP8 bank `depth` deep laid for `shares` devices lays its codes
    (`Fp8Bank.laid`): each share of `depth / shares` entries where it lies in the 128-deep steps it spans
    (`fp8_share_steps`), zeros beside it, share after share: a bank's codes, as each device's share is laid
    within a split (`coded_rows.share_laid`). Static slices and zeros, on the host's arrays or the
    devices'."""
    share, xp = depth // shares, np if isinstance(plane, np.ndarray) else jnp
    steps, laid = fp8_share_steps(share), []
    for start in range(0, depth, share):
        offset = start % STEP
        laid.append(xp.pad(plane[..., start:start + share],
                           [(0, 0)] * (plane.ndim - 1) + [(offset, steps * STEP - offset - share)]))
    return xp.concatenate(laid, -1)


def _fp8_laid_planes(bank: Fp8Bank, shares: int) -> tuple:
    """`bank`'s codes and scales laid for `shares` devices splitting its depth (`Fp8Bank.laid_over`): the
    program `Fp8Bank.laid_where` places them by."""
    held = bank.laid_over(shares)
    return held.codes, held.scales


type PackedBank = NvFp4 | MxFp8Bank | Fp8Bank
PACKED_BANKS = (NvFp4, MxFp8Bank, Fp8Bank)
"""The packed matrices an expert bank is served as (`[experts, depth, width]`): a checkpoint's codes under
their blocks' scales, each stating its planes' axes by its matrix's (`leaf_axes`)."""
WORD_PACKED_FORMATS = (NvFp4, TernaryWeights, Bf16Window)
"""Word-packed matrix formats handled by `Dense._packed` and `gemm._packed_gemm`."""
PACKED_FORMATS = (*WORD_PACKED_FORMATS, MxFp8Bank, Fp8Bank)
"""The packed matrices a variables tree holds in its `QUANTIZATION` collection, a layer's served as its
codes (`dense.packed_matrix`), each stating its encoder's `form`, which its products check (`checked`), and
a checkpoint holding it as its record (`stored`), the digest beside its words that a restore checks
(`restored`)."""


@dataclasses.dataclass(frozen=True)
class _Record:
    """A packed matrix type's checkpoint record (`stored`) and the one split of its fields both directions
    read: its data fields (`leaves`, the matrix's array leaves) and its static ones but its digest
    (`static`). The record type holds the leaves, then the digest `form` a leaf, then the static fields as
    its structure, keyed and ordered as the matrix type registered them while its digest was a leaf (before
    row 13700): every checkpoint, an earlier Dew's too, holds the same leaves at the same paths, and a
    collection's integrity digest reads the same."""

    type: type
    leaves: tuple[str, ...]
    static: tuple[str, ...]

    @classmethod
    def of(cls, matrix_type) -> "_Record":
        fields = dataclasses.fields(matrix_type)
        leaves = tuple(field.name for field in fields if not field.metadata.get("static"))
        # A placement's own layout (`Fp8Bank.laid`) is no checkpoint's: a record holds the matrix whole.
        static = tuple(field.name for field in fields if field.metadata.get("static")
                       and field.name != "form" and field.metadata.get("stored", True))
        record = dataclasses.make_dataclass(
            f"Stored{matrix_type.__name__}",
            [*((name, object) for name in leaves), ("form", object),
             *((name, object, dataclasses.field(metadata={"static": True})) for name in static)], frozen=True)
        return cls(jax.tree_util.register_dataclass(record), leaves, static)


RECORDS = {cls: _Record.of(cls) for cls in PACKED_FORMATS}
"""Each packed matrix type's checkpoint record (`_Record`), by the type."""

RECORD_TYPES = tuple(record.type for record in RECORDS.values())
"""Every packed matrix's checkpoint record type (`RECORDS`), a node of a tree a checkpoint holds."""

_FIRST_LEAF: dict[type, str] = {
    **{cls: record.leaves[0] for cls, record in RECORDS.items()},
    **{record.type: record.leaves[0] for record in RECORDS.values()},
}


def placement_leaf(node) -> jax.Array | np.ndarray:
    """Primary array leaf of a packed matrix (`PACKED_FORMATS`) or its checkpoint record."""
    first = _FIRST_LEAF.get(type(node))
    if first is None:
        raise TypeError(f"expected packed matrix or checkpoint record, got {type(node).__name__}")
    return getattr(node, first)


def record_of(matrix, form):
    """Packed `matrix`'s record (`RECORDS`) holding `form` as its digest leaf (an array, or a restore's asked
    one), `matrix`'s other leaves and static fields its own (`matrix` a restore's template too): a bank its
    placement laid as it lies whole, its arrays unlaid and a template's shapes alike placed where whole
    (`Fp8Bank.whole`, `Fp8Bank.whole_shapes`), as a checkpoint holds every bank (rows 21775, 21823)."""
    if isinstance(matrix, Fp8Bank) and matrix.laid is not None:
        matrix = matrix.whole_shapes() if isinstance(matrix.codes, jax.ShapeDtypeStruct) else matrix.whole()
    record = RECORDS[type(matrix)]
    held = {name: getattr(matrix, name) for name in (*record.leaves, *record.static)}
    return record.type(**held, form=form)


def digest_placement(words) -> jax.sharding.Sharding | None:
    """Where a packed matrix's digest leaf lies beside its `words` (an array, or a restore's asked one): whole
    on every device of their mesh where a mesh places them, on their device where one holds them, on this
    process's first device where none places them; None for host words, whose digest stays on the host."""
    placed = getattr(words, "sharding", None)
    if isinstance(placed, jax.sharding.NamedSharding):
        return jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(),
                                          memory_kind=placed.memory_kind)
    if placed is not None:
        return placed if jax.sharding.is_single_device_sharding(placed) else None
    return jax.sharding.make_single_device_sharding(jax.local_devices()[0]) if isinstance(
        words, jax.ShapeDtypeStruct) else None


def stored(matrix):
    """The record a checkpoint holds of packed `matrix` (`record_of`): its form's bytes its digest leaf, a
    uint8 array placed beside its primary leaf (`digest_placement`; a checkpoint's local tier writes device
    arrays alone); a bank laid for a placement's devices whole, as every record holds it."""
    digest = np.frombuffer(matrix.form, np.uint8).copy()
    placed = digest_placement(placement_leaf(matrix))
    if isinstance(placed, jax.sharding.NamedSharding):
        digest = jax.make_array_from_callback(digest.shape, placed, lambda index: digest[index],
                                              dtype=np.uint8)
    elif placed is not None:
        digest = jax.device_put(digest, placed)
    return record_of(matrix, digest)


def restored(template, record):
    """The packed matrix of `template`'s type and static fields a checkpoint's `record` (`stored`'s, read
    back) holds: refused where a row of its digest this process holds (an earlier Dew's stack, a row a
    layer; none where its words lie on other processes' devices alone) is not this Dew's form, or the matrix
    fails its own check (`checked`), before any product reads its words; an NVFP4 matrix an earlier Dew
    packed in its staged form (`STAGED_FORM`, a pre-cutover checkpoint with no source weights beside it) its
    words repacked in this Dew's natural order (`natural_words`), its scales as stored; an FP8 release's bank
    a template holds laid checked whole as the record holds it, then laid as the template lies and placed
    where its planes are (`Fp8Bank.laid_where`, row 21775)."""
    name = type(template).__name__
    leaves = {name: getattr(record, name) for name in RECORDS[type(template)].leaves}
    if found := _digests(record.form, len(template.form)):
        if isinstance(template, NvFp4) and found == {STAGED_FORM}:
            # An earlier Dew's staged words (`STAGED_FORM`), repacked in this Dew's order, each code its own.
            leaves["words"] = natural_words(leaves["words"])
        else:
            _checked_form(found, template.FORM_OF, name, template.FACTORY)
    if isinstance(template, Fp8Bank) and template.laid is not None:
        whole = dataclasses.replace(template, laid=None, **leaves).checked()
        return whole.laid_where(template.laid[0], template.placements())
    return dataclasses.replace(template, **leaves).checked()


def _mxfp8_quantize_as(cls: type[MxFp8], x: jax.Array, live: jax.Array | None, *, transpose: bool,
                       rounded: jnp.dtype | None, tiled: bool) -> MxFp8:
    """`MxFp8.quantized` body shared by the module-level `functools.partial` span and subclasses."""
    from dew.nn.kernels import mx_quantize

    whole = tiled and whole_scale_tiles(x, formats_of.MXFP8.depth, transpose=transpose)
    launched = mx_quantize.quantized(x, transpose=transpose, live=live, rounded_to=rounded,
                                     tiled=tiled and whole)
    if launched is not None:
        codes, scales = launched
        return cls(codes, *laid(scales, tiled, whole))
    return cls._arithmetic(x, transpose=transpose, live=live, rounded_to=rounded, tiled=tiled)


def _mxfp8_quantize(x: jax.Array, live: jax.Array | None, *, transpose: bool, rounded: jnp.dtype | None,
                    tiled: bool) -> MxFp8:
    """Pure module-level `MxFp8.quantized` span target for `_PARTIAL_SPAN_STATEMENTS` reuse."""
    return _mxfp8_quantize_as(MxFp8, x, live, transpose=transpose, rounded=rounded, tiled=tiled)


def _nvfp4_quantize_as(cls: type[NvFp4Block], x: jax.Array, tensor_scale: jax.Array | None,
                       live: jax.Array | None, *, transpose: bool, tiled: bool,
                       slices: tuple[int, ...]) -> NvFp4Block:
    """`NvFp4Block.quantized` body shared by the module-level `functools.partial` span and subclasses."""
    from dew.nn.kernels import nvfp4_quantize

    whole = tiled and whole_scale_tiles(x, formats_of.NVFP4.depth, transpose=transpose,
                                       copies=len(slices) or 1)
    launched = nvfp4_quantize.quantized(x, tensor_scale, transpose=transpose, live=live,
                                        tiled=tiled and whole, slices=slices)
    if launched is not None:
        codes, scales, scale = launched
        held, placed = laid(scales, tiled, whole)
        return cls.packed(codes, held, scale, tiled=placed)
    blocks, axis = _source_blocks(live_rows(x, live), formats_of.NVFP4.depth, transpose)
    blocks = blocks.astype(at_least_fp32(x.dtype))

    def encode(values, scale):
        return bits.nvfp4_blocks(values, axis, scale, encoded=True)

    def restore(codes, scales):
        return bits.decoded(codes, bits.E2M1) * jnp.expand_dims(scales.astype(blocks.dtype), axis)

    terms, scale = bits.nvfp4_slices(blocks, tensor_scale, slices, encode=encode, restore=restore)
    codes, scales = terms[0]
    shape = list(x.shape)
    if len(terms) > 1:
        shape[axis - 1] *= len(terms)
        scale_shape = list(scales.shape)
        scale_shape[axis - 1] *= len(terms)
        packed, factors = zip(*terms, strict=True)
        codes = jnp.stack(packed, axis=axis)
        scales = jnp.stack(factors, axis=axis).reshape(scale_shape)
    codes = codes.reshape(shape)
    if transpose:
        codes, scales = codes.swapaxes(-1, -2), scales.swapaxes(-1, -2)
    held, placed = laid(scales, tiled)
    return cls.packed(nvfp4_quantize.packed(codes), held, scale, tiled=placed)


def _nvfp4_quantize(x: jax.Array, tensor_scale: jax.Array | None, live: jax.Array | None, *,
                    transpose: bool, tiled: bool, slices: tuple[int, ...]) -> NvFp4Block:
    """Pure module-level `NvFp4Block.quantized` span target for `_PARTIAL_SPAN_STATEMENTS` reuse."""
    return _nvfp4_quantize_as(NvFp4Block, x, tensor_scale, live, transpose=transpose, tiled=tiled,
                              slices=slices)
