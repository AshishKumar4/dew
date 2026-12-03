"""The recurrence template's Mosaic GPU mainloop (design §6: one skeleton a template, over an instruction
family's bundle, `mosaic.Family`): the chunked rule's forward as fla's launches (`dew.nn.kernels.fla_gdn`,
`fla_kda`: the fused solve, the launch split, 64-token chunks), each program calling the algebra's tile
functions (`recurrence_algebra`) between the bundle's products, for every rule the chunked op's hooks name
(`recurrence.Hooks`) as values rather than code paths: a decay a head, a key dimension's or none (zero), with
or without the delta rule (without it the identity inverse: no solve, each token's write its values gated),
Mamba2's rated decay through its log gates. It names no instruction, layout or barrier: the call's family
(`FAMILIES`, the device's: mma.sync's, wgmma's) runs a program's roles (`roles`), streams its tiles into
shared memory (`stream`, `walk`), issues its products into fresh accumulators (`summed`, `products`), stages
a register operand for one (`staged`) and lays its tiles and vectors (`rows_of`, `columns_of`, `iota`); its
staging tiles' swizzle is Mosaic GPU's inference.

- solve (a decay a head, the delta rule): a chunk's `(I + A)^-1` for `A = tril(beta_s (k_s . k_t) exp2(g_s -
  g_t), -1)` (`algebra.system`), inverted by doubling on the chunk's tile (`algebra.doubled`): a family's
  product is a warpgroup's 64 rows, which hold no 16-row block of their own; and in the same program the
  weighted keys and values below, the inverse applied in registers (`_solved`);
- intra (a decay a key dimension): each chunk's scores and system, each pair of sub-chunks' decay factored
  on the tensor cores (`algebra.key_block_pairs`), each sub-chunk's own pairs each their own decay
  (`algebra.key_diagonal_pairs`), the system inverted by a launch of its own under the delta rule;
- weighted: `w = A (k beta exp2(g))` and `u = A (v beta)` (`algebra.weighted`) from a stored inverse (a
  decay a key dimension's, the backward's recomputed forward), and under a decay a key dimension the keys
  decayed to their chunk's end (`algebra.key_decayed_write`);
- states: each sequence's chunks in order over a value block, the memory `[Dk, BV]` carried in fp32 key
  slices of 64, each chunk storing the memory it enters and its corrected values (`algebra.corrected`,
  `scalar_write`, `carried`);
- output: each chunk's output from the memory it entered and its own pairs (`algebra.chunk_output`,
  `key_decayed_output`).

Every launch takes whole 64-token chunks: a packed or ragged call's tokens are laid out a chunk at a time
first, a chunk's rows past its tokens zero and its prefix past them held at its last token (fla's masked
loads), so a program's loads and stores are whole tiles; an aligned call's chunks are its rows as they are.
A decay a head's prefix is compensated, a `(hi, lo)` pair in base 2 within each chunk (`algebra.prefix`); a
key dimension's is that pair's high half alone, rounded once (`intra._prefix`), as fla_kda reads one fp32
cumulative sum.

A 16-bit call's numbers are fla's (`fla_gdn.chunk_gated_delta_rule`'s): the values the launches pass (the
inverse, `w`, `u`, the memories and the corrected values) and the operands the algebra rounds are in its
dtype, the memory fp32 across chunks; a training call whose write gate takes the keys' side (Mamba-2's SSD)
passes its chunk boundaries' memories, their gradients and its write's gated keys in two bf16 limbs, its
64-token chunks crossing four times mamba_ssm's boundaries (`Call.limbed`). An fp32 call keeps them fp32, and
its products take each operand as the run's forms ask (`_parts`): under the accurate forms as three bf16 parts
summing to it exactly (`product.formed`), its product the six of the parts' whose orders sum under three, an
fp32 product's accuracy; under the fast forms as itself, a TF32 operand, on a family whose products take
transposed TF32 operands (mma.sync's, `_fast_parts`: JAX's default precision for an fp32 product, and fla's,
which its recording holds it to), else as `FAST_PARTS` bf16 parts.

The fast backward's launches and the plan of a call's launches, forward and backward, are
`mainloop_backward`'s, on this module's machinery. Decode is not on the mainloop: a one-token step takes
`recurrence.step` (row 1424 for its Mosaic form)."""

import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, recurrence_algebra as algebra, tables, tuning
from dew.nn.kernels.templates import axes, bundles, cost, mosaic, product, resources, swizzling
from dew.nn.kernels.templates.cost import Stated, stored
from dew.nn.kernels.templates.operands import Issuer, Parts
from dew.nn.kernels.templates.persistent import Scheduled
from dew.nn.kernels.templates.recurrence.state_checkpoint import memory_landing, memory_stored, memory_stores
from dew.nn.kernels.templates.recurrence.table import (
    Table,
    program_refs,
    stored_split,
    table_landing,
    table_stored,
    taken_by,
    turn_load_scale,
)
from dew.nn.kernels.templates.resources import largest_live_set


def bundle_dtype(dtype) -> jnp.dtype:
    """The 16-bit operands a call of `dtype`'s products take on a bundle (`bundles.of`'s dtype): its own, an
    fp32 call's bf16 parts."""
    return jnp.dtype(jnp.bfloat16 if jnp.dtype(dtype) == jnp.float32 else dtype)


def family_of(dtype=jnp.bfloat16) -> mosaic.Family | None:
    """The bundle of the device's instruction family for a call of `dtype` (`bundles.of`), None where the
    mainloop has none (a CPU's)."""
    return bundles.of(generation.device_generation(), bundle_dtype(dtype), scoped=True)


def issued(dtype=jnp.bfloat16) -> tuple[mosaic.Family, bool]:
    """The bundle a call of `dtype`'s launches issue by, and whether Mosaic GPU's interpreter runs them: the
    device's (`family_of`), else, off a GPU or within an interpreted assumption (`generation.assumed`), the
    interpreted target's (`generation.interpreted_target`), so a CPU's check of an A100's route runs
    mma.sync's bundle at the A100's facts (row 5194: wgmma's alone had been interpreted)."""
    family = family_of(dtype)
    if family is not None and generation.backend() == 'gpu':
        return family, False
    interpreted = bundles.of(generation.interpreted_target().generation, bundle_dtype(dtype), scoped=True)
    assert interpreted is not None, "the interpreted target's generation has a bundle for every dtype"
    return interpreted, True

def value_unit(family: mosaic.Family) -> int:
    """The values' padded width's step on `family`'s bundle: a staged operand's narrowest block of 16-bit
    columns (`Family.narrowest_columns`), which a value tile (`Call.value_block`) and a walk's value block
    divide."""
    return family.narrowest_columns(jnp.bfloat16)


def values_unit(family: mosaic.Family, value_width: int, *, kept: bool, per_key: bool) -> int:
    """The step a call's `value_width` values are padded in on `family`'s bundle: whole value tiles
    (`value_unit`), which the fast backward's launches step through (`Call.value_block`), but whole tiles
    (`block_of`) where its fast backward reads what the forward keeps (`kept`) and either the decay is a key
    dimension's or the family's products read their operands from registers and the values fit one tile. A
    decay a key dimension's key memory backward walks key blocks down to 8 rows, whose memories' cp.async
    copies tile only at whole 128-byte rows, an A100's at a 16-wide value tile refused ('Number of tiles is
    not a multiple of 4', jsf-narrow80; a per-head launch's memories take a tile's 64 rows). mma.sync's
    query-key backward at a 16-wide value tile spilled on calls within one tile, which walk one value block
    either way (keys 16 and values 8 wide, 16 and 64 value heads a key head: 255 registers and a 200- to
    232-byte frame against a stated 232, M-JS-195), where at a whole tile it was refused at derivation; past
    one tile its whole value tiles keep the padding's work off, Nemotron-H 4B's 80-wide values training in
    3799.4 us a step on an A100 against 4628.8 at 96 (M-JS-195)."""
    whole = per_key or (family.operands_in_registers and value_width <= block_of(family))
    return block_of(family) if kept and whole else value_unit(family)


def padded_widths(family: mosaic.Family, key_width: int, value_width: int, *, kept: bool, per_key: bool,
                  tiles: "Tiles | None" = None) -> tuple[int, int]:
    """A call's keys' width padded to whole tiles of `family`'s bundle (`block_of`) and its values' to whole
    steps (`values_unit`), and, at chosen `tiles`, to the steps its walks' and output's blocks divide: the
    one derivation a plan's costing (`template._widths`) and the operands its launches allocate
    (`chunk_forward.prepared`) both read."""
    unit = values_unit(family, value_width, kept=kept, per_key=per_key)
    if tiles is not None:
        unit = math.lcm(unit, tiles.block_v * tiles.walkers, tiles.block_o or tiles.block_v)
    block = block_of(family)
    return axes.whole(key_width, block), axes.whole(value_width, unit)


def block_of(family: mosaic.Family) -> int:
    """A tile's width on `family`'s bundle: the keys' and values' column blocks and the memory's key slices,
    the widest depth its products step over in 16-bit operands (`Family.depths`), whose bf16 parts an fp32
    call's products take too."""
    return family.depths(jnp.bfloat16)[0]


@dataclasses.dataclass(frozen=True)
class Keys(resources.ByLaunch):
    """The block a config's narrowable launches (`Launch.block`) walk where a compile found one spilling with
    its producers' and residents' ladders run out (`template.Mosaic._narrowed`), every other launch its
    derivation's own: a launch whose need sits at a thread's registers on a family whose products read
    registers spills at some calls and holds at others with the same code (the gated delta net's keys'
    backward at Qwen3.5-27B's packed training on an sm120, 8 bytes at 255 registers, row 13064; the SSD's
    query-key backward on an sm80 at 24 bytes and 255 registers, rows 14261, 14264), and half its block
    halves its tiles or operand fragments."""

    def halved(self, blocks: Mapping[str, int], narrowest: int) -> "Keys | None":
        """These with each of `blocks`' launches whose halved block still meets `narrowest` at half the
        block it walks now; None where none can narrow further."""
        narrowed = {name: block // 2 for name, block in blocks.items() if block // 2 >= narrowest}
        return self.held(narrowed) if narrowed else None


@dataclasses.dataclass(frozen=True)
class Tiles:
    """A forward's tiles, the recurrence template's config, derived from the call's shape and the device's
    and its bundle's facts (`templates.recurrence.template.Mosaic.derived`): the value block the states
    launch splits the values into (`block_v`), the chunks it has in flight (`stages`), the output
    launch's value block (`block_o`), the states launch's where None, and the value blocks of one sequence
    and head a walk program takes, one a consumer role beside one producer (`walkers`: the states and
    reverse launches'; their chains overlap on one multiprocessor and their keys stream once). `forward`
    are the tiles a forward without a gradient takes where they differ: no fast backward reads its states
    launch's block, which a training call's tiles narrow to hold it."""

    block_v: int
    stages: int
    block_o: int | None = None
    walkers: int = 1
    forward: "Tiles | None" = None
    chunk: int = dataclasses.field(kw_only=True)
    """The tokens a chunk (`Call.chunk`), derived as the other tiles are (`template.Mosaic.derived`)."""
    producers: resources.Producers = dataclasses.field(default_factory=resources.Producers, kw_only=True)
    """The registers its launches lower their producers to where a compile found them spilling at fewer
    (`template.Mosaic._raised`), every other launch's at the least."""
    residents: resources.Residents = dataclasses.field(default_factory=resources.Residents, kw_only=True)
    """The most programs a multiprocessor holds of its launches where a compile found them spilling with
    their producers' ladders run out (`template.Mosaic._fewer`), every other launch's as many as its plan
    holds."""
    rate_boundary: Literal['both', 'entered', 'leaving'] = dataclasses.field(default='both', kw_only=True)
    """Which BF16 SSD training boundary keeps a residual limb for dA; both outside measured cells."""
    grouped_read: bool = dataclasses.field(default=False, kw_only=True)
    local_scores: bool = dataclasses.field(default=False, kw_only=True)
    keys: Keys = dataclasses.field(default_factory=Keys, kw_only=True)
    """The key block its launches of their own key block walk where a compile found them spilling with
    their producers' and residents' ladders run out (`template.Mosaic._narrowed`), every other one the
    call's."""

    @property
    def output_block(self) -> int:
        return self.block_v if self.block_o is None else self.block_o

    def at(self, kernels: Collection[str]) -> "Tiles":
        """What a launch building `kernels` is given of them: all of them but the other launches' producers
        and residents, its kernels' caps alone at each level (the call's tiles and its forward's), so a
        producer's raise or a launch's program fewer leaves every other launch given what it was
        (`template.Mosaic.emitted`, `tuning.lowered_once`)."""
        return dataclasses.replace(self, producers=self.producers.only(kernels),
                                   residents=self.residents.only(kernels), keys=self.keys.only(kernels),
                                   forward=None if self.forward is None else self.forward.at(kernels))


def per_key_refusal(dtype, *, rounded: bool) -> str | None:
    """Why the mainloop refuses a call of `dtype` under a decay a key dimension, None where it takes it: its
    intra launch factors each pair of sub-chunks' decay (`algebra.key_block_pairs`), each sub-chunk's own
    pairs each their own decay (`algebra.key_diagonal_pairs`), and rounds each side's gate once, where the
    fp32 recurrence rounds each pair's (1.98 times its distance from float64 in an fp32 call, fam-t). That
    bars an fp32 call at its exact products (the accurate forms, the portable math's at IEEE, the owner's
    "fp32 if accurate"), not one under the run's fast forms (`rounded`, `recurrence_chunk.chunk_rounding`),
    whose bar is fla's TF32 (fla_kda 1,887 to 4,849 times the fp32 recurrence's distance on an A100 and a
    GH200, M-JS-90)."""
    if jnp.dtype(dtype) == jnp.float32 and not rounded:
        return "an fp32 call's decay a key dimension at exact products is the portable math's"
    return None


FAST_PARTS = 2
"""The bf16 parts of an fp32 operand under the run's fast forms where its products take no transposed TF32
operand (`_fast_parts`): 16 of its significand's 24 bits, past TF32's 10, JAX's default precision for an
fp32 product (and fla's), their products the parts' three pairs whose orders sum under two. TF32 itself
takes no transposed operand on a warpgroup MMA ('Only f16 WGMMA supports transposes', tf32-sm90 at the gaps'
first head)."""


def _fast_parts(family: mosaic.Family) -> int:
    """The parts an fp32 operand takes under the run's fast forms on `family`: itself, as TF32, where its
    products take transposed TF32 operands (`Family.transposes_tf32`, mma.sync's), JAX's default precision for
    an fp32 product and fla's (Triton's tf32 dot); else `FAST_PARTS` bf16 parts."""
    return 1 if family.takes_tf32 and family.transposes_tf32 else FAST_PARTS


def _parts(dtype, family: mosaic.Family, fast: bool = False) -> int:
    """The parts a product takes an operand of `dtype` as on `family`: one for 16 bits; for fp32
    `_fast_parts` under the run's fast forms (`fast`), else three."""
    if jnp.dtype(dtype) != jnp.float32:
        return 1
    return _fast_parts(family) if fast else product.bf16_part_count(jnp.float32, accurate=True)


def diagonal(size: int, family: mosaic.Family) -> jax.Array:
    """A `[size, size]` tile's diagonal, in `family`'s layout."""
    shape = (size, size)
    return family.iota(shape, 0) == family.iota(shape, 1)


@dataclasses.dataclass(frozen=True)
class Operand:
    """A launch's operand in global memory, `[parts * rows, columns]`: its parts (`product.formed`) stacked
    `rows` apart, each `[rows, columns]`, and `dtype` its value's (fp32 where three parts)."""

    rows: int
    parts: int
    dtype: jnp.dtype

    @property
    def stored(self) -> jnp.dtype:
        """The dtype its parts are stored in."""
        return jnp.dtype(jnp.bfloat16 if self.parts > 1 else self.dtype)

    def views(self, ref, row, rows: int, column, columns: int) -> list:
        """Its parts' views `[rows, columns]` from `row` and `column`."""
        return [ref.at[pl.ds(p * self.rows + row, rows), pl.ds(column, columns)] for p in range(self.parts)]

    def vectors(self, ref, row, column, columns: int) -> list:
        """Its parts' views of row `row`, `[columns]` from `column`."""
        return [ref.at[p * self.rows + row, pl.ds(column, columns)] for p in range(self.parts)]

    def pieces(self, value) -> list:
        """`value` as its parts in their stored dtype, largest first (`product.formed`)."""
        pieces = product.formed(value.astype(jnp.float32), self.parts) if self.parts > 1 else (value,)
        return [piece.astype(self.stored) for piece in pieces]

    def store(self, ref, value, row, rows: int, column, columns: int, *, family: mosaic.Family,
              smem, wait: bool = True) -> None:
        """`value` `[rows, columns]` as its parts at `row` and `column`, through `smem` (a `[rows, columns]`
        tile of its stored dtype the launch lands its stores in, `_landed`), its last copy left in flight
        unless `wait` (`Family.stored`, `walk_stores`)."""
        family.stored(self.pieces(value), self.views(ref, row, rows, column, columns), smem=smem, wait=wait)

    @property
    def leading(self) -> "Operand":
        """Its leading part alone, an operand of its stored dtype over the same array: the value rounded once
        (`product.formed`'s first part), which a reader of one rounding takes."""
        return dataclasses.replace(self, parts=1, dtype=self.stored)

    def landing(self, rows: int, columns: int) -> tuple:
        """A store's `landing` entry (`launch_kernel`): a `[rows, columns]` tile in its stored dtype."""
        return (rows, columns), self.stored

    def shape(self, columns: int) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((self.parts * self.rows, columns), self.stored)

    def split(self, x):
        """`x` `[rows, columns]` in its dtype as its stacked parts (`product.stacked`)."""
        if self.parts == 1:
            return x.astype(self.dtype)
        return product.stacked(x, self.parts)

    def joined(self, x):
        """Its stacked parts `x` as the value `[rows, columns]` they sum to, fp32 (`product.joined`)."""
        return product.joined(x, self.parts)


ROUNDED_PREFIX_REACH = 2.0 ** 10
"""The largest base-2 prefix a chunk's decays reach where a decay a key dimension's rounded sum alone stands
for its compensated pair in any call (`prefix_limbs`): half an ulp there, 2^-14, a pair's decay's relative
1e-5, below a bf16 product's rounding; check 1 held it against fla at every Kimi delta attention cell and
stability regime (scratch jsf-prefixC)."""

LOG2_DECAY_FLOOR = -160.0
"""The least base-2 log decay a token a decay a key dimension's rounded prefix takes where no bound holds its
chunk within `ROUNDED_PREFIX_REACH` (`Call.clamped`): below fp32's least subnormal, 2^-149, so a pair across
a token at it decays to zero, and its gradient through it is zero, as below it. Its chunk's prefix then within
64 x 160, half an ulp there 2^-11, a pair's decay's relative 3.4e-4, inside a 16-bit call's rounding, where
the prefix unclamped (a log decay of -2^26) rounded a later pair's -1 to zero, its decay one where it is
exp(-1) (row 12067)."""


def prefix_limbs(per_key: bool, decay_bound: float | None, chunk: int, dtype) -> int:
    """The fp32 arrays a decay's prefix within a chunk of `chunk` tokens takes (`intra._prefix`,
    `algebra.prefix`): a decay a key dimension's rounded sum alone, as fla_kda's one fp32 cumsum, where its
    layer bounds its decays a token by `decay_bound` so a chunk's prefix stays within `ROUNDED_PREFIX_REACH`
    (Kimi delta attention's -5 a token: 461), or where its call's operands are 16-bit (`dtype`), its decays
    clamped at `LOG2_DECAY_FLOOR` (`Call.clamped`); else the compensated pair's two, as a decay a head's
    (an fp32 call's unbounded decays: its rounding past an fp32 one's)."""
    if not per_key:
        return 2
    if bounded_prefix(decay_bound, chunk):
        return 1
    return 1 if jnp.dtype(dtype).itemsize == 2 else 2


def clamps(per_key: bool, decay_bound: float | None, chunk: int, dtype) -> bool:
    """Whether a call's log decays are clamped at `LOG2_DECAY_FLOOR` before their prefix is summed: a decay a
    key dimension's rounded prefix (`prefix_limbs`) that no bound holds within `ROUNDED_PREFIX_REACH`."""
    return prefix_limbs(per_key, decay_bound, chunk, dtype) == 1 and not bounded_prefix(decay_bound, chunk)


DECAY_FLOOR = LOG2_DECAY_FLOOR / algebra.LOG2_E
"""`LOG2_DECAY_FLOOR` as a natural log decay, the operands' (`clamped`)."""


def clamped(decays: jax.Array) -> jax.Array:
    """`decays`, natural log decays, at least `DECAY_FLOOR` (`Call.clamped`'s calls): a decay below it raised
    to it, one at it kept, so the clamp's derivative at the floor is one, as `clamped_gradient` applies (a
    maximum's splits a tie)."""
    return jnp.where(decays < DECAY_FLOOR, DECAY_FLOOR, decays)


def clamped_gradient(decays: jax.Array, gradient: jax.Array) -> jax.Array:
    """`clamped`'s derivative applied to `gradient`, the log decays `decays`': none below the floor, a
    decay there zero in fp32 at the floor too; the gradient itself at the floor and above, where the clamp
    is the decay itself."""
    return jnp.where(decays < DECAY_FLOOR, 0.0, gradient)


def bounded_prefix(decay_bound: float | None, chunk: int) -> bool:
    """Whether decays bounded below by `decay_bound` a token hold a chunk of `chunk` tokens' base-2 prefix
    within `ROUNDED_PREFIX_REACH`."""
    return decay_bound is not None and chunk * -decay_bound * algebra.LOG2_E <= ROUNDED_PREFIX_REACH


LIMBS = 2
"""The bf16 limbs a limbed call's chunk boundaries pass in (`limbed`, `product.formed`): 16 of fp32's 24
bits, a normal value's two limbs within 2^-16 of it where one limb rounds it by up to 2^-8 (bf16's unit
roundoff; tests/interval_certificates.py's `two_parts_reach`), below bf16's normals and at its saturation
not relatively."""


def keys_gated(delta: bool, held_parts: int, values_gated: bool) -> bool:
    """Whether a call's write gate takes the keys' side (`Call.gated_keys`): without the delta rule, its
    values passed between launches in one part (a 16-bit call's under the run's fast forms, `chunk_forward`'s
    `held`), its write not gated on the values (`values_gated`)."""
    return not delta and held_parts == 1 and not values_gated


def paired(gated_keys: bool, per_key: bool, apart: int) -> bool:
    """Whether a call's launches walk its chunk's pairs and its tokens' contractions a block of the role's
    rows at a time (`Call.pair`): a decay a head's whose write gate takes the keys' side (Mamba-2's SSD, a
    lightning call's), every pair a product of its two tokens alone. A key dimension's decay (the intra
    launch's), the delta rule's solve and a readout apart from its group's writes (`Call.apart`) couple the
    chunk's pairs whole."""
    return gated_keys and not per_key and not apart


def limbed(gated_keys: bool, dtype, *, alone: bool) -> bool:
    """Whether a call's chunk boundaries pass in `LIMBS` bf16 limbs rather than one (`Call.limbed`): each
    entered memory, its gradient, and its write's gated keys (`algebra.keys_gated_carried`) for a bf16
    keys-gated training call (not `alone`). At 64-token chunks (4x mamba_ssm's 256 at Nemotron-H 4B), one
    limb left `dA` 1.74-1.96x mamba_ssm's float64 error on A100 (M-JS-300c); two limbs on memories, gradients
    and gated keys cut it to 0.003x (row 7877; partial sets 0.84-1.43x, row 14301), and no device holds
    256 tokens (`template.chunk_of`: <= 128). Forward alone stays on par at one limb; no fp16 call without
    the delta rule trains on the template (`mainloop_backward.fast_backward_form`)."""
    return gated_keys and jnp.dtype(dtype) == jnp.bfloat16 and not alone


@dataclasses.dataclass(frozen=True)
class Call:
    """A call's static geometry: value heads over key heads (`group`), key and value widths (whole blocks),
    the chunk-laid rows (`rows`), the inputs' operand form (`given`, the queries', keys' and values') and the
    values passed between the launches' (`held`), whether its decay is a key dimension's (`per_key`), whether
    it runs the delta rule (`delta`), the bundle its launches issue by (`family`), and whether they are
    interpreted."""

    heads: int
    group: int
    width: int
    value_width: int
    rows: int
    given: Operand
    held: Operand
    per_key: bool
    delta: bool
    family: mosaic.Family
    interpret: bool
    target: generation.GpuTarget
    chunk: int
    """The tokens a chunk (`Tiles.chunk`): every launch's tiles' rows, its square's sides."""
    ranged: bool = False
    """Whether its solve holds the chunk inverse at fp32's range: a 16-bit delta rule whose form proves no
    bound on the inverse's entries (`recurrence.Hooks.inverse_bound`), its merges in bf16 parts
    (`_merging`)."""
    unit_pairs: bool = False
    """Whether every operand of its own pairs is at most one in size: its keys of unit norm
    (`recurrence.Hooks.l2norm`'s, or as `Hooks.write_bound` declares, `Hooks.inverse_bound`'s contract), its
    queries so (`l2norm`, or as `Hooks.unit_queries` declares) and its system's rows (write gates at most
    one, `write_bound`). An own pair's decay may then fold into its key before the row's product
    (`recurrence_algebra.decayed_key`, `key_diagonal_bands`), all it loses below normal in the exact product
    too, as fla's token-parallel diagonal folds it (row 7299); a row of 2^100 against a key of 2^-100
    across a decay of 2^-60 lost its term so (#3703 review). Else the row times the key first; the
    backward's terms keep theirs either way, a gradient's strip unbounded against a key's decayed product."""
    decay_bound: float | None = None
    """The least log decay a token its layer proves (`recurrence.Hooks.decay_bound`), None where it proves
    none: under a decay a key dimension, whether its prefix's rounded sum alone holds (`prefix_limbs`)."""
    values_gated: bool = False
    """Whether a call without the delta rule whose values pass between launches in their 16-bit dtype gates
    its write on the values, as fla's simple GLA does (its route's, `recurrence_chunk.simple_gla`: each
    token's value times its decay to the chunk's end, rounded before `k^T v`, `chunk_fwd_kernel_h`), not on
    the keys' rows, as mamba_ssm's SSD does (`gated_keys`). The two part at fp32's edge: a key of 2^64 and a
    value of (145/128) 2^64 decayed by exp(-0.1268) write (16385/16384) 2^128 rounded on the key, past
    fp32's largest, and (255/256) 2^128 on the value (base review 3ee9253c9 F1)."""
    apart: int = 0
    """The tokens of a group whose readout reads the state after its update less the group's writes
    (`recurrence.Hooks.reads` 'apart', a token's ranks `Hooks.ranks`, mamba_ssm's Mamba-3, whose caller
    weighs them apart), zero where the readout reads the whole state: its scores and their gradient keep the
    pairs of later groups alone (`algebra.chunk_scores`', `local_gradient`'s and `scores_gradient`'s
    `apart`), a decay a head without the delta rule."""
    producers: resources.Producers = dataclasses.field(default_factory=resources.Producers)
    """Its tiles' (`Tiles.producers`)."""
    residents: resources.Residents = dataclasses.field(default_factory=resources.Residents)
    """Its tiles' (`Tiles.residents`)."""
    keys: Keys = dataclasses.field(default_factory=Keys)
    """Its tiles' (`Tiles.keys`)."""
    rate_boundary: Literal['both', 'entered', 'leaving'] = 'both'
    decayed: bool = True
    """Whether a gradient reaches its decay (`mainloop_backward.kept_backward`'s): a layer whose decay is a
    constant (MiniMax's lightning slopes, `dew.nn.mixers.lightning`) takes none, so its backward forms no
    pair terms (`algebra.scores_gradient`'s `paired`), no memory decay's trace and no decay gradient, as
    fla's lightning backward (`chunk_bwd_dqkwg` under `g_gamma`) forms none."""
    local_scores: bool = False
    head_slope: bool = False
    unit_write: bool = False
    compensated_values: bool = True
    """Whether the scores' gradient compensates its value products across the value blocks where they take
    fp32's parts (`mainloop_backward._compensated_values`, rows 15301, 15314); the backward's retry takes the
    one accumulator's (`mainloop_backward.gradients`)."""
    alone: bool = False
    """Whether it is a forward no gradient follows, keeping nothing (`chunk_forward.kept_forward`'s `keeps`):
    its launches named apart (`named`), so a compile's refusal of one is the forward's alone and not a
    training call's at its tiles, whose forward runs launches of the same work (row 10559)."""

    def producer(self, launching: Callable) -> int | None:
        """The registers the producer of the launch `launching` makes (`launch_kernel`'s, named for it)
        lowers to (`Tiles.producers`), None at the least."""
        return self.producers.of(named(f"recurrence{launching.__name__}", self))

    def at(self, kernels: Collection[str]) -> "Call":
        """What a launch building `kernels` is given of it: all of it but the other launches' producers and
        residents (`Tiles.at`)."""
        return dataclasses.replace(self, producers=self.producers.only(kernels),
                                   residents=self.residents.only(kernels), keys=self.keys.only(kernels))

    def key_block(self, name: str) -> int:
        """The key block the launch `name` walks (`Tiles.keys`), the call's (`block`) where none narrowed
        it."""
        return self.keys.of(name) or self.block

    @property
    def gated_keys(self) -> bool:
        """Whether the write gate scales keys/scores in fp32 before rounding rather than values (`keys_gated`,
        as mamba_ssm places `dt`; rounding `x dt` added a rounding step). Calls with `values_gated` do not."""
        return keys_gated(self.delta, self.held.parts, self.values_gated)

    @property
    def pair(self) -> int:
        """Rows of a block of a chunk's pairs (`P`): `Family.role_rows` where `paired` holds (SSD, lightning),
        else the whole chunk. Every launch walks a chunk's pairs in blocks of `pair`."""
        return (min(self.chunk, self.family.role_rows) if paired(self.gated_keys, self.per_key, self.apart)
                else self.chunk)

    @property
    def walks_values(self) -> bool:
        """Whether `_reverse` forms `dv` (delta rule's `w^T dv` and per-key decay's `key_reverse_carried`);
        without them `_local_back` computes `dv` per chunk in parallel (cut Lightning's A100 reverse 3x,
        M-JS-341)."""
        return self.delta or self.per_key

    @property
    def fuse_scores(self) -> bool:
        """A held-slope, ungrouped Lightning head needs no separate score-gradient consumer: a full readout's
        alone, its fused score gradient keeping the diagonal a readout `apart` drops (row 15195)."""
        return (self.local_scores and self.unit_write and not self.decayed and self.group == 1
                and self.pair_blocks == 1 and not self.apart
                and self.held.parts == self.given.parts == 1)

    @property
    def pair_blocks(self) -> int:
        """A chunk's blocks of `pair` rows."""
        return self.chunk // self.pair

    @property
    def limbed(self) -> bool:
        """Whether its chunk boundaries pass in `LIMBS` bf16 limbs (`limbed`): its memories, their gradients
        and its write's gated keys (`memories`, `write_keys`), a training call's whose write gate takes the
        keys' side in bf16."""
        return limbed(self.gated_keys, self.held.dtype, alone=self.alone)

    def _crossing(self, rows: int) -> Operand:
        """A value its chunks' boundaries pass, `rows` of them: in `LIMBS` bf16 limbs where they pass so
        (`limbed`), else as `held`."""
        if self.limbed:
            return Operand(rows, LIMBS, jnp.dtype(jnp.float32))
        return dataclasses.replace(self.held, rows=rows)

    @property
    def write_keys(self) -> Operand:
        """The form a keys-gated write takes its gated keys in for its product (`algebra.keys_gated_carried`,
        `_keys_gated_write`), its rows the call's."""
        return self._crossing(self.rows)

    @property
    def gates(self) -> Operand:
        """A decay a key dimension's prefix (`intra._prefix`), `[rows, heads * width]` fp32."""
        return Operand(self.rows, 1, jnp.dtype(jnp.float32))

    @property
    def chunks(self) -> int:
        return self.rows // self.chunk

    @property
    def block(self) -> int:
        """A tile's width (`block_of`)."""
        return block_of(self.family)

    @property
    def value_block(self) -> int:
        """A value tile's width where a launch takes the values' whole width a block at a time: the widest
        dividing both the tile's width and the values' (`values_unit`'s multiple, `prepared`). Padded to the
        tile's width, Nemotron-H 4B's 80-wide heads ran 128 wide, the forward's every launch 1.6 times the
        columns and 0.30 ms of XLA's pads and slices around its 1.25 on an A100 (ssd-kernels-a100-d8d788006),
        a training step's 0.40 ms of them around its 2.42 on an H100 (M-JS-38b)."""
        return math.gcd(self.value_width, self.block)

    @property
    def prefix_limbs(self) -> int:
        """The fp32 arrays its decay's prefix within a chunk takes (`prefix_limbs`)."""
        return prefix_limbs(self.per_key, self.decay_bound, self.chunk, self.given.dtype)

    @property
    def clamped(self) -> bool:
        """Whether its log decays are clamped at `LOG2_DECAY_FLOOR` before their prefix is summed: a decay a
        key dimension's rounded prefix that no bound holds within `ROUNDED_PREFIX_REACH`."""
        return clamps(self.per_key, self.decay_bound, self.chunk, self.given.dtype)

    def _boundary_memory(self, rate: str) -> Operand:
        form = self._crossing(self.chunks * self.heads * self.width)
        return form.leading if self.limbed and self.rate_boundary == rate else form

    @property
    def memories(self) -> Operand:
        return self._boundary_memory('leaving')

    @property
    def gradient_memories(self) -> Operand:
        return self._boundary_memory('entered')

    @property
    def entered(self) -> Operand:
        """The memories as the output launch reads them (`output.output_launch`), and the fast backward its
        memory decay's sum (`mainloop_backward._memory_sum`): `memories`, their leading limb alone where they
        pass in limbs (`limbed`), as mamba_ssm's output reads its `prev_states` rounded once and as a forward
        alone holds them. Each reads a chunk's memory once: the outputs on par so (M-JS-300c), the decay's
        sum 5.5e-5 of Nemotron-H 4B's rate gradient's error at one limb against the port's whole 0.072 (row
        7877), where the rate's ranges (`algebra.memory_gradients`) read both limbs."""
        return self.memories.leading if self.limbed else self.memories


def part_names(name: str, parts: int) -> tuple[str, ...]:
    """A stream's parts' names, `name0`, `name1`, ...: every launch's blocks, views and slots by part
    (`stream_blocks`, `stream_views`, `stream_tile`) and any set of them a launch picks out by name."""
    return tuple(f"{name}{p}" for p in range(parts))


def stream_blocks(**blocks) -> dict:
    """Each named stream's parts' blocks (`part_names`): `blocks[name]` its tile's shape and its `Operand`."""
    return {part: (shape, operand.stored) for name, (shape, operand) in blocks.items()
            for part in part_names(name, operand.parts)}


PREFIX_STREAMS = ("gates", "lows")
"""The streams a decay a key dimension's prefix takes in its launches, a limb each (`Call.prefix_limbs`): its
rounded sum, and the compensated pair's low half where its call keeps it."""


def limb_blocks(call: Call, rows: int, columns: int) -> dict:
    """The prefix's streams' tiles by name (`stream_blocks`' entries), `[rows, columns]` each in its form."""
    return dict.fromkeys(PREFIX_STREAMS[:call.prefix_limbs], ((rows, columns), call.gates))


def limb_views(call: Call, refs: Sequence, row, rows: int, column, columns: int) -> dict:
    """The prefix's streams' views by name (`stream_views`' entries) of its launch's refs `refs`, a limb's
    each, `[rows, columns]` from `row` and `column`."""
    return {name: call.gates.views(ref, row, rows, column, columns)
            for name, ref in zip(PREFIX_STREAMS[:len(refs)], refs, strict=True)}


def limb_tiles(call: Call, slots) -> tuple:
    """The prefix's limbs' tiles of a step's slots (`stream_tile`), in the gates' form."""
    return tuple(stream_tile(slots, name, call.gates) for name in PREFIX_STREAMS[:call.prefix_limbs])


def stream_tile(slots, name: str, operand: Operand, rows=None, columns=None) -> Parts:
    """Stream `name`'s slot (its parts `name0`, `name1`, ...) as a `Parts`, at a block of `rows` or `columns`
    (`pl.ds`) where given."""
    def view(ref):
        if rows is not None:
            ref = ref.at[rows, :]
        return ref if columns is None else ref.at[:, columns]

    return Parts((view(slots[part]) for part in part_names(name, operand.parts)), operand.dtype)


def stream_views(index_map=None, /, **parted) -> dict:
    """A launch's streams' views by stream part name (`Family.opened`'s `(ref, index_map)`, `rings.viewed`),
    `parted[name]` a list of an operand's parts' views: step `i` the `i`-th tile of the stream's rows down
    its view, as wide as the view (the whole view where the stream's tile is), or the tile `index_map(i)`
    names."""
    return {part: (view, _down if index_map is None else index_map) for name, views in parted.items()
            for part, view in zip(part_names(name, len(views)), views, strict=True)}


def column_tile(call: Call, slots, name: str, operand: Operand, j, width: int | None = None):
    """Stream `name`'s slot's `j`-th block of `width` columns, `call.block` where None (`stream_tile`)."""
    width = call.block if width is None else width
    return stream_tile(slots, name, operand, columns=pl.ds(j * width, width))


def block_stored(call: Call, ref, row, column, smem, width: int | None = None):
    """An algebra's emit (`emit(kind, index, grad)`) storing each block's gradient as it comes, in the
    operands' dtype (as fla's prepare_wy_repr_bwd writes them), to `ref`'s `index`-th block of `width`
    columns (`call.block` where None) from `column` on the chunk's rows from `row`, through `smem`
    (`Operand.store`)."""
    held = dataclasses.replace(call.held, rows=call.rows)
    width = call.block if width is None else width

    def stored(kind: str, index: int, grad) -> None:
        del kind
        held.store(ref, grad, row, call.chunk, column + index * width, width, family=call.family, smem=smem)

    return stored


def prefix_reader(call: Call, refs: dict, head, *, streamed: bool, first):
    """Reader of a chunk's prefix a `Call.pair` block at a time: `read(slots)` returns `(rows, columns)`
    loading block `b` from stream slots (`streamed`) or global memory at `head, first` on demand so vectors
    do not stay live across steps (reading all in a prologue spilled 400 B on A100 at 128, M-JS-339)."""
    family, pair = call.family, call.pair

    def at(slots, name, b):
        return (slots[f"{name}0"].at[pl.ds(b * pair, pair)] if streamed
                else refs[name].at[head, pl.ds(first + b * pair, pair)])

    def read(slots):
        def rows(b):
            return tuple(family.rows_of(at(slots, name, b)) for name in ("gate", "low"))

        def columns(b):
            return tuple(family.columns_of(at(slots, name, b)) for name in ("column_gate", "column_low"))

        return rows, columns

    return read


def triangle(r: int, b: int) -> int:
    """The place of a chunk's block of pairs `(r, b)`, `b <= r`, among its lower triangle's, row by row."""
    return r * (r + 1) // 2 + b


def vector_views(chunk, head, **refs) -> dict:
    """The streams of a chunk's vectors (`refs[name]`, a decay a head's `[HV, R]` prefix halves or write
    gates), each its own stream `{name}0` of the head's row at the chunk (`vector_blocks`), where the
    family's copies move a one-dimensional block (`Family.copies_vectors`), none where they do not."""
    return {part_names(name, 1)[0]: (ref.at[head], lambda i: (chunk,)) for name, ref in refs.items()}


def vector_blocks(call: Call, *names, rows: int | None = None) -> dict:
    """The streamed blocks of `vector_views`' streams, `rows` fp32 each (a chunk's where None), where the
    family copies them."""
    return ({part_names(name, 1)[0]: ((call.chunk if rows is None else rows,), jnp.float32) for name in names}
            if call.family.copies_vectors else {})


def _down(step) -> tuple:
    """A view's block indices at `step`: its `step`-th row tile, from its first column."""
    return step, 0


def halves_tiled(family: mosaic.Family, staging):
    """`staging`'s tiles, each a product may read as its right operand staged where its family's products
    split their columns between two halves of whole tiles (`Family.right_swizzle`): one wider than a tile of
    the swizzle its rows fill whose halves are no whole tiles of it, at the right operand's swizzle, the rest
    as layout inference stages them. A 96-column value block staged at its rows' 64 bytes, 32 bf16 columns a
    tile, failed to lower on tcgen05 at either dtype ("The M or N MMA instruction size was chosen to be 48,
    which is not a multiple of the tiling of the non-contracting dimension 32", Nemotron-H 4B's SSD forward
    at a value block of 96, armada jsf-lower96b), as its streams were capped (`Tcgen05Chunks.streams`). It
    restages by a tile's shape, not by the product reading it: a left operand or a tile read into registers
    that meets the condition takes the narrower swizzle too, correct at some of its bandwidth."""
    def tiled(tile: plgpu_core.GPUMemoryRef):
        if tile.transforms or len(tile.shape) != 2:
            return tile
        columns = tile.shape[-1]
        widest = swizzling.swizzle_columns(tile.dtype, resources.widest_swizzle(tile.dtype, columns))
        if columns <= widest or columns // 2 % widest == 0:
            return tile
        return swizzling.staged(tile.shape, tile.dtype, family.right_swizzle(tile.dtype, columns))

    return jax.tree.map(tiled, staging, is_leaf=lambda leaf: isinstance(leaf, plgpu_core.GPUMemoryRef))


def staging_tiles(operand: Operand, *shapes) -> tuple:
    """A product site's staging tiles, a part of `operand`'s form each, for each of `shapes`."""
    return tuple(tuple(plgpu.SMEM(shape, operand.stored) for _ in range(operand.parts)) for shape in shapes)


def _merges(call: Call) -> tuple:
    """The inverse's staging tiles (`algebra.doubled`'s 'merge' products, both operands fp32 registers): three
    sets, the system's kept across the levels and each level's inverse across its two products, each set a
    `[C, C]` tile an operand's part: an fp32 call's three bf16 parts, a 16-bit call's one fp16, 11 significant
    bits as the TF32 fla merges its blocks in, where the inverse is rounded to the call's 8 after. fla inverts
    its 16-row diagonal blocks by fp32 forward substitution and merges in TF32; every doubling level here
    rounds to fp16, about 2^-12 absolute on the inverse under aligned keys, a sixth of the bf16 rounding
    both arms share. fp16's range holds the inverse and each merge's product of it where the call's form
    proves its entries at most two (`recurrence.Hooks.inverse_bound`: unit keys, write gates at most two).
    Unnormalized keys with `beta |k|^2` past two grow it geometrically, past fp16's largest in about 16 tokens
    (row 2381): such a `ranged` call's merges take fp32's range in bf16 parts (`_merged`), two of them, where
    three spilled the solve on an A100 and an H100 and one put a normalized call's inverse 2.1 to 2.7 times as
    far from float64; two keep 16 bits, past the TF32 fla merges in."""
    chunk = call.chunk
    merged = _merged(call)
    tile = (chunk, chunk)
    return tuple(tuple(plgpu.SMEM(tile, merged.stored) for _ in range(merged.parts)) for _ in range(3))


def merge_parts(family: mosaic.Family, dtype, *, held: int, ranged: bool) -> int:
    """The parts the doubling's merges take in fp32 (`_merged`): `held` for fp32, `_fast_parts` for `ranged`
    16-bit or bf16 (fp16 underflows tiny write gates below 2^-24, row 8569), else zero (fp16; row 9521)."""
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return held
    if ranged or dtype == jnp.bfloat16:
        return _fast_parts(family)
    return 0


def _merged(call: Call) -> Operand:
    """The form the doubling's merges take the inverse and its power in (`_merges`, `merge_parts`)."""
    parts = merge_parts(call.family, call.held.dtype, held=call.held.parts, ranged=call.ranged)
    if parts:
        return Operand(call.rows, parts, jnp.dtype(jnp.float32))
    return Operand(call.rows, 1, jnp.dtype(jnp.float16))


def solve_persistent(call: Call) -> bool:
    """Whether the doubling solve (`_solved`) runs persistent: false on `mma.sync` with
    fp32-range merges, where the persistent loop's divmod registers push TF32 solves over 255 (row 9637)."""
    return not (call.family.operands_in_registers and _merged(call).dtype == jnp.float32)


def summing_staging(call: Call) -> tuple:
    """`algebra.summed_pairs`' staging: the fp32 operand's three bf16 parts its 'summed' product takes,
    staged, none where the family's products read their left operands from registers
    (`Family.operands_in_registers`, `summed_issuer`: `Issuer`'s register operand), the triangle's one part
    (`product.Exact`), and the scratch its columns' sums across warps take (`column_sums`). Staged on an A100,
    the parts' 24 KB put the scores' backward at keys 256 wide past its block (174080 bytes against 166912,
    wide-bwd at b3de8f293). A block of the chunk's pairs at a time (`Call.pair`)."""
    chunk = call.pair
    exact_parts = product.bf16_part_count(jnp.float32, accurate=True)
    staged = (() if call.family.operands_in_registers
              else staging_tiles(Operand(chunk, exact_parts, jnp.dtype(jnp.float32)), (chunk, chunk)))
    return (*staged, (plgpu.SMEM((chunk, chunk), jnp.bfloat16),), column_sums_scratch(call))


def column_sums_scratch(call: Call) -> tuple:
    """The shared memory the family's column sums take (`Family.column_scratch` fp32 entries), none where
    its reductions take Mosaic GPU's implicit scratch."""
    entries = call.family.column_scratch
    return (plgpu.SMEM((entries,), jnp.float32),) if entries else ()


def column_sums(call: Call, reserved: tuple):
    """A `[rows, columns]` value's column sums in the family's reduction (`Family.column_sums`), through the
    shared memory `column_sums_scratch` reserved for them."""
    return lambda value: call.family.column_sums(value, reserved[0] if reserved else None, call.interpret)


def summed_issuer(staging: tuple, call: Call) -> tuple:
    """`algebra.summed_pairs`' issuer and column sums on `summing_staging`'s staging: its fp32 operand's parts
    staged, or held in registers where the family's products read them there."""
    *staged, exact, scratch = staging
    parts = (product.bf16_part_count(jnp.float32, accurate=True)
             if call.family.operands_in_registers else staged[0])
    return Issuer(call, {"summed": parts, "summed.exact": exact}), column_sums(call, scratch)


def _merging(staging, call: Call) -> Issuer:
    """The inverse's products on `_merges`' staging tiles."""
    return Issuer(call, {"merge": list(staging)})


def chunk_liveness(index: int):
    """A chunk's program's liveness (`launch_kernel`'s `live`): its chunk, the `index`-th input's entry
    (`taken`), holds tokens."""
    return lambda at, refs: refs[index][at["chunks"]] > 0


@dataclasses.dataclass(frozen=True)
class Held:
    """What a launch's consumer thread holds in registers, as its program states it: the tiles it carries
    across its steps (`carried`, each `(rows, columns, dtype)`) and the tiles each of its phases holds at once
    (`phases`, a tuple of such lists): its accumulators, an operand's parts, a product's pairs and their
    masks."""

    carried: Sequence = ()
    phases: Sequence = ()

    def registers(self, family: mosaic.Family, addressed=()) -> int:
        """A consumer thread's registers at the program's peak (`resources.live_registers`), beside its
        addresses into the shared tiles it stages and lands itself (`addressed`, the function's)."""
        return resources.live_registers(family, self.carried, *self.phases, addressed=addressed)

    def entry(self, family: mosaic.Family) -> int:
        """The registers a thread of its program launches with at least, its fp32 tiles its products'
        accumulators (`Issuer.entry_floor`)."""
        return family.entry_floor([*self.carried, *(tile for phase in self.phases for tile in phase)])


def addressed(staging: tuple, landing: dict) -> list:
    """The shared tiles a launch's consumer thread reads and writes through its registers, each `(shape,
    dtype)` a role's own (`resources.addresses`): its staging tiles and its stores' landings."""
    staged = [(tile.shape, tile.dtype) for tile in jax.tree.leaves(staging, is_leaf=lambda leaf: hasattr(
        leaf, "shape"))]
    return staged + list(landing.values())


def f32(rows: int, columns: int) -> tuple:
    """An fp32 tile `[rows, columns]` (`Held`'s)."""
    return rows, columns, jnp.float32


def held_tile(operand: Operand, rows: int, columns: int) -> list:
    """`operand`'s tile `[rows, columns]` as registers hold it: its parts, each in its stored dtype."""
    return [(rows, columns, operand.stored)] * operand.parts


def masks(rows: int, columns: int) -> list:
    """The int32 tile a tile's masks compare, its rows' lag behind its columns (`algebra._lags`); the
    inverse's doubling compares its rows and columns apart, two (`masks(...) * 2`)."""
    return [(rows, columns, jnp.int32)]


def product_fragments(call: Call, lhs: tuple, rhs: tuple, *, rhs_transposed: bool = False,
             rhs_swizzle: int | None = None, lhs_staged: bool = False,
             rhs_staged: bool = False) -> list:
    """The operand fragments one product `[rows, depth] @ [depth, columns]` holds at once where the family's
    products read registers (`Family.operands_in_registers`), its left operand `lhs` `(operand, rows,
    depth)` a step deep and its right one `rhs` `(operand, depth, columns)` a sub-step
    (`Family.fragment_depth`), or where it is staged transposed (`rhs_transposed`: its depth its stage's
    columns, a key tile's in `Q Kᵀ`) a whole swizzle of its depth (`rhs_swizzle` bytes, the widest its rows
    fill where None), as its load takes it (`Family.rhs_fragment_depth`), each in the warps replicating it
    (`lhs_copies`, `rhs_copies`): the GEMM's own rule (`resources.operand_fragments`, each operand's parts);
    none where they read shared memory. A register operand staged for this product states that source
    (`lhs_staged`, `rhs_staged`): its value dies before the reload, so their live sets are separate."""
    (left, rows, depth), (right, _, columns) = lhs, rhs
    return resources.operand_fragments(
        call.family, rows, depth, columns, resources.OperandRead.of(left, staged=lhs_staged),
        resources.OperandRead.of(right, swizzle=rhs_swizzle, staged=rhs_staged, transposed=rhs_transposed))


@dataclasses.dataclass(frozen=True)
class Launch:
    """A launch as planned (`template.planned`): its name (`recurrence_states`, ...), its programs
    and each one's threads (its bundle's warpgroups, `Family.warpgroups`), the shared memory a program
    allocates (its streams' slots and barriers and its staging tiles, as its bundle declares them), the
    registers a consumer thread holds at its program's peak (`resources.live_registers` of the tiles it
    states), the chunks in flight, the bytes a step streams in, the programs a multiprocessor holds of it at
    once (`resources.plan`; zero where it holds none, a config past the device), its consumer roles, and the
    bundle it issues by (`family`: the call's, or the layout a launch takes for itself, `widest_layout`),
    which every check of it reads."""

    name: str
    programs: int
    threads: int
    shared: int
    registers: int
    stages: int
    step_bytes: int
    resident: int = 1
    consumers: int = 1
    family: mosaic.Family | None = None
    producer: int | None = None
    """The registers its producer role is lowered to (`resources.Launch.producer`), which its register model
    reads (the gate holds the split its schedule runs)."""
    ring: resources.Launch | None = dataclasses.field(default=None, compare=False)
    """What its plan read (`resources.plan`'s launch: its streams scoped at each depth, its registers and
    roles) where its ring's depth is its tiles' (`Tiles.stages`, `launch_kernel`'s `ringed`), which
    `deepened` plans at another depth; None for every other launch, whose plan no depth of the tiles moves."""
    reducing: int = 0
    """The warpgroups whose arithmetic reduces across their warps implicitly, each its share of Mosaic GPU's
    scratch (`launch_kernel`'s `reducing`): an own pairs' launch taking anchored products
    (`anchored.step`), whose guard reduces a tile."""
    block: int | None = None
    """The narrowable block this launch walks (its key block for `_keys_back`, its product value block for
    `_query_key` where products read registers), which `template.Mosaic._narrowed` halves past its residency
    ladder; None where the launch narrows no block of its own."""

    def deepened(self, stages: int, target: generation.GpuTarget) -> "Launch":
        """This launch as a trace at tiles `stages` deep on `target` records it: its plan at that depth
        (`resources.plan` under `target`, whose facts it reads, its ring `stages` deep, its residency the most
        that depth holds, none where none holds it); itself where its ring is not its tiles' (`ring`)."""
        if self.ring is None or self.ring.floor == stages:
            return self
        ring = dataclasses.replace(self.ring, floor=stages, most=stages)
        family = self.family
        assert family is not None, "a ringed launch records its bundle"
        with generation.assumed(target):
            found = resources.plan([ring], family, target)
        plan = found[0] if found else None
        return dataclasses.replace(self, shared=plan.shared if plan else resources.shared_bytes(
            family, ring.scope(stages)), stages=stages, resident=plan.programs if plan else 0, ring=ring)


PLANNED: contextvars.ContextVar[list | None] = contextvars.ContextVar("planned", default=None)
"""Where `template.planned` collects its launches; None where they run."""


STATIC = ("call", "tiles", "scale", "keeps", "applies", "out_dtype", "solves", "normed", "products")
"""A launch's static arguments, by name (`lowered_once`): its call's geometry, bundle and target, its tiles
and its constants (an output launch's epilogue among them, `output.Normed`); its every other argument an
array or None."""


_ALONE = "recurrence_alone"
"""A forward alone's kernels' prefix (`named`), no other launch's name's."""


def named(name: str, call: "Call | None") -> str:
    """The kernel `name` (`recurrence...`) as `call` launches it: a forward alone's `_ALONE...`
    (`Call.alone`), a prefix no other launch's name starts, as the template matches a kernel to its launch
    (`template._owner`, the longest name it starts with); a backward retried with the one accumulator's value
    sum (`Call.compensated_values` false) its own `..._one_sum`, its scores' gradient another kernel than the
    compensated backward's beside it in one program (`report.kernel_bodies`)."""
    if call is None:
        return name
    name = name.replace("recurrence", _ALONE, 1) if call.alone else name
    return name if call.compensated_values else f"{name}_one_sum"


def ran_alone(kernel: str) -> bool:
    """Whether a forward alone launched `kernel` (`named`): a refusal of it is that product's alone."""
    return kernel.startswith(_ALONE)


def building(kernels: Callable[[Callable], Collection[str]]) -> Callable[[Callable], Callable]:
    """`lowered_once` for launches building the `kernels` of their function: each given its call and tiles
    narrowed to those kernels' producers (`Call.at`, `Tiles.at`), named as its call launches them
    (`named`)."""
    return tuning.lowered_once(STATIC, configured=("call", "tiles"), at="tiles",
                               kernels=lambda launch, given: [named(kernel, given.get("call"))
                                                              for kernel in kernels(launch)],
                               unless=lambda: PLANNED.get() is not None)


lowered_once = building(lambda launch: (f"recurrence{launch.__name__}",))
"""A launch lowered once a configuration (`tuning.lowered_once`): a launch's program closes over its call,
so each call traced its own and a hybrid model's step lowered its layers' identical kernels one by one. Its
one kernel is `recurrence<function>`, `launch_kernel`'s name for it (`building` where a launch names its own).
Planning (`template.planned`) traces every call, each launch recording itself (`launch_kernel`). Its kernels
are emitted at its `tiles`, a training config's own or its forward's (`Tiles.forward`, a forward alone's),
which their names read."""


def shared_allocation(call: Call, blocks: dict, staging: tuple, landing: dict, *, once: dict | None = None,
                      consumers: int = 1, swizzles: dict[str, int] | None = None, reduces: bool = True,
                      after: tuple = (), issues: bool = True, together: tuple[int, ...] = (),
                      sums: tuple[int, ...] = (), reducing: int = 0, after_walks: tuple = ()
                      ) -> tuple[Callable[[int], dict], Callable[[int], resources.Scope], tuple, dict]:
    """A launch's shared memory at a ring depth, as `launch_kernel` lays it: its walked streams' and its
    streams loaded once' allocations (each its own; a pipelined family's stages are its allocation's), which
    a program opens with their views by name ('walked', 'once'), the scope they make with its staging and
    landing tiles a role (`_roles_staged`, `_landed`), whose bytes `resources.shared_bytes` counts, and those
    staging tiles (its landing's last) and landing tiles: the one account a launch's legality and its plan
    both read; a launch issuing no products (not `issues`) scopes none of theirs, and one whose arithmetic
    reduces across warps implicitly its `reducing` warpgroups' share of the scratch (`resources.Scope`).
    Its staging tiles read only past its walks (`after_walks`, `launch_kernel`'s) are counted as one scope
    of their own past the walks, the larger of it and each walk's, where its family scopes its walks apart
    (`Family.walks_scoped`), beside its staging otherwise, as `Family.scoped` allocates them; neither in the
    staging returned."""
    family = call.family
    staged, landed = _roles_staged(staging, landing, consumers)
    staged = (*staged, _landed(landed, family))
    # The products' shared memory and barriers where the family keeps them (`Issuer.product_held`, of the
    # scratch `launch_kernel` scopes beside the staging), as wide as any staged tile, past the walks or not.
    scoped = _products_scoped(call, blocks, (*staging, *after_walks), consumers, issues, together, sums)
    products, addresses = family.product_held(scoped), family.product_addresses(scoped)
    # Past the walks, one scope of their own (`after_walk.scoped`), on a family scoping its walks apart a
    # walk's scope beside them (the larger counted), else the program's beside its staging.
    apart = (tuple(jax.tree.leaves(after_walks)),) if family.walks_scoped and after_walks else ()
    beside = () if family.walks_scoped else after_walks

    def allocations(depth: int) -> dict:
        opened = {"walked": family.streams(blocks, depth, consumers, swizzles=swizzles)}
        if once:
            opened["once"] = family.streams(once, 1, consumers)
        return opened

    def scope(depth: int) -> resources.Scope:
        found = allocation_scope(family, allocations(depth), (*staged, *products, *beside), reduces=reduces,
                                 after=after, addresses=addresses)
        return dataclasses.replace(found, walks=(*found.walks, *apart), reducing_warpgroups=reducing)

    return allocations, scope, staged, landed


def _products_scoped(call: Call, blocks: dict, staging: tuple, consumers: int, issues: bool,
                     together: tuple[int, ...] = (), sums: tuple[int, ...] = ()) -> tuple | None:
    """The products a launch's family scopes memory for (`Family.scoped`'s `products`): its roles' and each
    width one of its tiles' (its streams', its staging's) or the chunk's, the widths of the sums its walk
    holds across its steps (`sums`, `mosaic.Walk.sums`) and of the groups it sums together (`together`,
    `Issuer.summed_together`'s, each its own accumulator); None where it issues none (a launch of elementwise
    work alone, `own_pairs`': an sm100's tensor memory scoped for none cost one 16 bytes of spills,
    jsf-sm100-redgreen)."""
    if not issues:
        return None
    return consumers, _product_widths(blocks, staging, call.chunk), (), (), sums, together


def allocation_scope(family: mosaic.Family, streams: dict, staged: tuple, *, reduces: bool = True,
                     after: tuple = (), addresses: int = 0) -> resources.Scope:
    """A program's allocations by lifetime (`resources.Scope`, whose bytes `resources.shared_bytes` counts as
    Mosaic GPU's resource estimate does): its `streams`' as the family states where they live
    (`Family.lifetimes`: the program's, or each walk's own), its `staged` tiles and barriers the program's,
    the tiles it scopes `after` its walks (`final_memory_landing`), its unaligned `addresses` (a tensor memory
    allocation's, `Issuer.product_addresses`), and whether it `reduces` across warps:
    Mosaic GPU reserves the reduction scratch for a kernel with any reduction and none without (an A100's
    solve launch asked for its tiles' 90112 bytes alone, SE-family-a100-0c8018352)."""
    program, walks = list(jax.tree.leaves(staged)), []
    for allocated in streams.values():
        held, walked = family.lifetimes(allocated)
        program += jax.tree.leaves(held)
        walks += walked
    return resources.Scope(program=tuple(program), walks=tuple(walks), after=tuple(after), reduces=reduces,
                           addresses=addresses)


def _inverse_flops(chunk: int) -> float:
    """The tensor FLOPs of a `chunk`'s inverse (`algebra.doubled`): two whole-tile products a doubling level,
    from two-wide blocks to the chunk's (`log2(C) - 1` levels), each `2 C^3`, masked after they issue."""
    return 4 * chunk ** 3 * (int(math.log2(chunk)) - 1)


def walk_stores(family: mosaic.Family, stores: int):
    """A walk step's `stores` stores, each through its own landing tile and left in flight (`wait=False`):
    `before()` ahead of each waits until at most `stores - 1` of the thread's stores still read their tiles,
    the oldest of them the same tile's in the step before, so a step's stores overlap the next step's work
    (the states walk waited out each, 9.5% of its samples, SE-sass-h100-be7214123). `sequence_walk` waits
    them out after its last step."""
    return lambda: family.store_wait(stores - 1)



def _landing_keys(landing: dict, family: mosaic.Family) -> dict:
    """Each store's landing tile by name (`_landed`'s keys): its own, or on a family whose stores finish when
    they return (`Family.walks_scoped`) one a shape and dtype, its stores' in turn: an A100's states launch
    held three 4 KB tiles of one form, which kept its walk one stage deep (two needed 15 KB less)."""
    shared = family.walks_scoped
    return {name: f"{shape}-{jnp.dtype(dtype).name}" if shared else name
            for name, (shape, dtype) in landing.items()}


def _landed(landing: dict, family: mosaic.Family) -> dict:
    """A launch's stores' shared-memory tiles, `landing[name]` a store's `(shape, dtype)`, by key
    (`_landing_keys`): every family's stores go through shared memory (`Family.stored`, `Family.added`; a TMA
    copy, or rows through registers where a GPU has none), since a product layout's register store of a tile
    to global memory leaves partial 32-byte sectors (JAX's `plan_gmem_transfer` refuses it)."""
    keys = _landing_keys(landing, family)
    return {keys[name]: plgpu.SMEM(shape, dtype) for name, (shape, dtype) in landing.items()}


def _planned_launch(call: Call, launch: resources.Launch) -> resources.LaunchPlan | None:
    """A launch's ring depth and the programs a multiprocessor holds of it (`resources.plan` of `launch`: its
    stated registers and its streams scoped at each depth from its floor to its most), None where it holds at
    none: a config past the device, whose record says so (`Launch.resident` zero) and
    `template.Mosaic.legal` refuses."""
    found = resources.plan([launch], call.family, call.target)
    return found[0] if found else None


def _laid(call: Call, scope: Callable[[int], resources.Scope], registers: int, tiles: int, *,
          stages: int | tuple[int, int] | None, consumers: int = 1, entry: int = 0,
          most_programs: int | None = None) -> tuple[resources.LaunchPlan | None, int, resources.Launch]:
    """A launch's plan, its programs and what its plan read (`resources.Launch`, its streams `scope`d at each
    depth and its stated `registers`): a persistent launch's (`stages` None) as many as a multiprocessor
    holds at once, at most its `tiles`, its rings up to two deep where they run on across its tiles (a
    family's whose walks do not scope their streams apart, `Family.walks_scoped`), at the plan that hides the
    most latency (`resources.hidden`), so a tile's loads go out under the last tile's work: a launch of
    one-step tiles whose program holds a multiprocessor's registers alone (each launch's 255 registers a
    thread an H100 holds one of, long-scoreboard stalls 51 to 73% of its time, SE-family-h100-80a38c02d; an
    A100's launches held one program each, a quarter of the warps fla's held, SE-family-a100-8c5b5b16a);
    any other a program a tile at its `stages`, or at the depth `resources.plan` takes between a `(floor,
    most)` pair's; None where no multiprocessor holds it (`_planned_launch`), a persistent launch then a
    program a multiprocessor; planned at setmaxnreg's least producer, its programs launching with `entry`
    registers a thread at least (`resources.Launch.entry`), at most `most_programs` of them a
    multiprocessor (its tiles' `Residents`)."""
    if stages is None:
        most = 1 if call.family.walks_scoped else 2
        launch = resources.Launch(scope, 1, registers, floor=1, most=most, entry=entry,
                                  most_programs=most_programs)
        found = _planned_launch(call, launch)
        held = cost.wave(call.target.multiprocessors, found.programs if found else 1)
        return found, min(tiles, held), launch
    floor, most = stages if isinstance(stages, tuple) else (stages, stages)
    launch = resources.Launch(scope, consumers, registers, floor=floor, most=most, entry=entry,
                              most_programs=most_programs)
    return _planned_launch(call, launch), tiles, launch


def _walk_laid(call: Call, scope: Callable[[int], resources.Scope], registers: int, grid: tuple, *,
               persistent: bool, stages, consumers: int, entry: int, most_programs: int | None) -> tuple:
    """`_laid`'s plan of a launch over `grid` and its stated registers: a `persistent` program walking more
    tiles than the launch's programs carries its next tile across the walk (`_persisted`), its index, its
    coordinates a grid axis each and its liveness, a register each, and is planned again with them.
    Unstated, the 4B gated delta net's packed output, its walk looping, stated 168 a consumer and spilled 16
    bytes there on an H100, none at 176, and none at 168 where its programs held every tile (jsf-out4b9: its
    SASS 56 SYNCS and 50 branches against 32 and 15; row 6495)."""
    tiles = math.prod(grid)
    found, programs, planning = _laid(call, scope, registers, tiles, stages=None if persistent else stages,
                                      consumers=consumers, entry=entry, most_programs=most_programs)
    if persistent and tiles > programs:
        registers += len(grid) + 2
        found, programs, planning = _laid(call, scope, registers, tiles, stages=None, consumers=consumers,
                                          entry=entry, most_programs=most_programs)
    return found, programs, planning, registers


def _tile_at(index, grid: tuple, grid_names: tuple) -> dict:
    """`grid`'s indices by name of a persistent loop's tile `index` (its first axis the slowest)."""
    flat, indices = index[0], {}
    for axis, extent in reversed(tuple(zip(grid_names, grid, strict=True))):
        flat, indices[axis] = flat // extent, flat % extent
    return indices


def _product_widths(blocks: dict, staging: tuple, chunk: int) -> tuple[int, ...]:
    """Each width a launch's products may take: a row or column count of a tile it streams or stages (a
    product's right operand, as it is or transposed), the chunk's or a sub-chunk's (`algebra.SUB`, the
    factored pairs' sub-chunk blocks), one a tensor instruction issues (16 to 256 columns, whole 16s)."""
    shapes = [shape for shape, _ in blocks.values()]
    shapes += [leaf.shape for leaf in jax.tree.leaves(staging) if hasattr(leaf, "shape")]
    found = {chunk, algebra.SUB, *(extent for shape in shapes if len(shape) >= 2 for extent in shape[-2:])}
    return tuple(sorted(width for width in found if 16 <= width <= 256 and width % 16 == 0))


def launch_kernel(program, call: Call, *, out_type, grid, grid_names, blocks: dict, stages: int | tuple, live,
                  steps: float, model: float, held: Held, staging: tuple = (), once: dict | None = None,
                  landing: dict | None = None, persistent: bool = False, reduces: bool = True,
                  after: tuple = (), consumers: int = 1, swizzles: dict[str, int] | None = None,
                  name: str | None = None, issues: bool = True, ringed: bool = False,
                  together: tuple[int, ...] = (), sums: tuple[int, ...] = (), reducing: bool = False,
                  after_walks: tuple = (), read: dict[int, jax.ShapeDtypeStruct] | None = None,
                  block: int | None = None):
    """`program(at, *refs, streams, staging, landing)` as a kernel over `grid`, `at` a tile's indices by the
    grid's axis names, run where `live(at, refs)` holds (a laid call's chunks and sequences are as many as its
    worst case, most of them empty): its streams' allocations (of `blocks`, `stages` deep, and of `once`'s
    blocks, loaded once, one deep; `Family.opened` takes them with their views), its staging tiles and its
    stores' (`landing`, `_landed`) scoped, named for its launch (`recurrence_solved`, ...; `name` where
    given; a launch of elementwise work alone, not `issues`, scopes no products' memory, `_products_scoped`).
    The program returns its walk (`mosaic.Walk`), which the kernel runs (`Transport.run`), or None
    where it runs its own roles (`sequence_walk`'s). `held` is what a consumer thread holds in registers
    (`Held`). Where `template.planned` collects launches, the launch's record (`Launch`) and zeros. Its cost
    is its kernel's emission (`emission.costed`) over the `steps` its walk takes a tile, each of its consumer
    roles taking each on its share (`cost.Stated`: a sequence's chunks, a laid call's mean over its
    sequences), and its bytes each operand's and output's once, an operand it reads part of at the extent
    `read` gives it by its position (a limbed call's memories, whose leading limb the output launch streams,
    `Call.entered`); `model` is the model's FLOPs a tile, which it declares to Dew's FLOP count apart
    (`Family.kernel`'s `model_flops`). Its producer lowers to the registers its call's tiles certified for
    it (`Call.producers`, by its name; `resources.producer_floor` where none), and its programs launch with
    the registers its products assemble at least (`Held.entry`, `resources.Launch.entry`).

    A `persistent` launch runs `grid`'s tiles on as many programs as the device's multiprocessors hold at
    once, its streams' rings running on across them (`_planned_launch`): the family's `persist` takes each
    tile's walk from its program at the tile's indices (`_tile_at`). A program that `reduces` none takes no
    reduction scratch (`_scope`; the compile gate holds its plan's shared memory to at least the compiled
    kernel's).
    `after` are the `(shape, dtype)` tiles its program scopes after its walks (`final_memory_landing`), which
    its plan counts beside them as its family scopes them. `after_walks` are staging tiles a program of one
    role reads only past its walk, which the launch scopes there (`Family.scoped`'s `after_walks`: their own
    scope after the walks where its family scopes its walks apart, the program's otherwise), the program
    given `after` (`after(fn)` runs `fn(*tiles)`): the intra walk's read-out on an A100 held one program a
    multiprocessor, 108,544 bytes, its walk's 32 KB and the read-out's 30 KB apart (row 13507). A `ringed`
    launch's `stages` are its tiles' ring (`Tiles.stages`), its record its plan's input (`Launch.ring`), which
    a plan at other tiles' depth reads.
    A program of `consumers` consumer roles (a walk's, `Tiles.walkers`) holds each staging and landing tile
    once a role, along a leading axis a role indexes (`role_tiles`): one role's products' tiles are no other's
    to write while its products read them. `together` are the widths of the groups a step sums together
    (`Issuer.summed_together`), each its own accumulator in the products' scratch; `sums` the widths of the
    sums its walk holds across its steps (`mosaic.Walk.sums`), which a family keeping them in memory of its
    own scopes there (`Issuer.keeps_sums`). A `reducing` program's roles reduce across their warps
    implicitly (`own_pairs._anchored_step`'s guard), each its share of scratch (`reducing_warpgroups`)."""
    family = call.family
    name = named(name or f"recurrence{program.__qualname__.split('.')[0]}", call)
    producer = call.producers.of(name)
    assert not after_walks or (consumers == 1 and not persistent), "a walk of one role reads past its walk"
    staging, after_walks = halves_tiled(family, staging), halves_tiled(family, after_walks)
    registers = held.registers(family, addressed((*staging, *after_walks), landing or {}))
    allocations, scope, staging, landing = shared_allocation(call, blocks, staging, landing or {}, once=once,
                                                             consumers=consumers, swizzles=swizzles,
                                                             reduces=reduces, after=after, issues=issues,
                                                             together=together, sums=sums,
                                                             reducing=consumers * reducing,
                                                             after_walks=after_walks)
    tiles = math.prod(grid)
    threads = 128 * family.warpgroups(consumers)

    # Planned at setmaxnreg's least: a raised producer moves registers within a program's pool, which its
    # entry sets and so how many programs a multiprocessor holds, and its consumers' share beside it is the
    # assembler's to certify (`template.Mosaic._raised`), not the model's.
    found, programs, planning, registers = _walk_laid(call, scope, registers, grid, persistent=persistent,
                                                      stages=stages, consumers=consumers,
                                                      entry=held.entry(family),
                                                      most_programs=call.residents.of(name))
    # Where no multiprocessor holds the launch, its record says so (`Launch.resident` zero), which the
    # template's legality refuses, and it builds at its shallowest depth, as a probe of the config compiles
    # it.
    shallowest = 1 if persistent else stages[0] if isinstance(stages, tuple) else stages
    stages = found.stages if found else shallowest
    streams = allocations(stages)
    collected = PLANNED.get()
    if collected is not None:
        stepped = sum(math.prod(shape) * jnp.dtype(dtype).itemsize for shape, dtype in blocks.values())
        record = Launch(name, programs, threads, resources.shared_bytes(family, scope(stages)), registers,
                        stages, stepped, found.programs if found else 0, consumers, family, producer,
                        planning if ringed else None, consumers * reducing, block)
        return functools.partial(_recorded, collected, record, out_type)

    # The products' own memory where the family's issuer keeps each (`Family.scoped`'s `products`): a
    # product's width is one of its tiles' (its streams', its staging's) or the chunk's.
    products = _products_scoped(call, blocks, (*staging, *after_walks), consumers, issues, together, sums)
    entry = _program_entry(program, call, staging=staging, landing=landing, streams=streams,
                           products=products, after_walks=after_walks, live=live, grid=grid,
                           grid_names=grid_names, persistent=persistent, producer=producer)
    entry.__name__ = name

    def charged(arrays) -> list:
        # Each operand's bytes once, an operand the launch reads part of at the extent it reads (`read`).
        return [read.get(index, array) for index, array in enumerate(arrays)] if read else list(arrays)

    def launched(*arrays):
        laid = ({"grid": (programs,), "grid_names": ("programs",)} if persistent
                else {"grid": grid, "grid_names": grid_names})
        # At its plan's residency (`resources.LaunchPlan.programs`), which its registers fit and its roles
        # raise to the share of (two query/key programs where one held, FS-WHY3-h100), its registers and its
        # producer's stated: its schedule moves registers where its model does (`RegisterModel.moves`), the
        # residency its plan took one fact with the registers its program holds.
        return family.kernel(entry, out_type=out_type, **laid, consumers=consumers, interpret=call.interpret,
                             name=name,
                             cost=Stated(steps * consumers * tiles,
                                         stored(*charged(arrays), *jax.tree.leaves(out_type))),
                             model_flops=int(model * tiles),
                             resident=found.programs if found else 1, registers=registers,
                             producer=producer, reducing_warpgroups=consumers * reducing)(*arrays)

    return launched


def _program_entry(program, call: Call, *, staging: tuple, landing: dict, streams: dict, products,
                   after_walks: tuple, live, grid, grid_names, persistent: bool, producer):
    """`launch_kernel`'s kernel body over its operands: `program`'s tile at its grid indices where `live`
    holds, its staging, its landings (`staging`'s last) and the tiles it reads past its walk (`after_walks`,
    the program given `after`) scoped (`Family.scoped`), and the walk it returns run (`Transport.run`), or,
    `persistent`, each tile's walk on as many programs as the device holds (`_persisted`)."""
    family = call.family

    def entry(*arrays):
        def run(staged, *, streams, after=None):
            *staged, lands = staged
            keys = _landing_keys(landing, family)
            lands = {name: lands[keys[name]] for name in landing}

            def given(at: dict) -> mosaic.Walk | None:
                """The tile's walk as its program gives it at its grid indices `at`, or None where the program
                runs its own roles (`sequence_walk`'s)."""
                return program(at, *arrays, streams=streams, staging=tuple(staged), landing=lands,
                               **({"after": after} if after_walks else {}))

            if persistent:
                _persisted(family, streams["walked"], given, live, arrays, grid, grid_names, call.interpret,
                           producer, once=streams.get("once"))
                return
            walked = given({axis: lax.axis_index(axis) for axis in grid_names})
            if walked is not None:
                # A walk's once streams (`mosaic.Walk.once`) its launch's `once` blocks.
                family.run(streams["walked"], walked, call.interpret, floor=producer,
                           once=streams.get("once"))

        if persistent:
            family.scoped(run, staging, streams=streams, products=products)
        else:
            # An empty program scopes nothing (Mosaic GPU's interpreter takes a scope's allocations in turn).
            at = {axis: lax.axis_index(axis) for axis in grid_names}
            pl.when(live(at, arrays))(lambda: family.scoped(run, staging, streams=streams, products=products,
                                                            after_walks=after_walks))

    return entry


def _recorded(collected: list, record: "Launch", out_type, *arrays):
    """A launch where `template.planned` collects launches (`launch_kernel`'s): its `record` collected, zeros
    of `out_type` its outputs."""
    del arrays
    collected.append(record)
    return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), out_type)


def _persisted(family: mosaic.Family, streams, given, live, arrays, grid: tuple, grid_names: tuple,
               interpret: bool, producer: int | None, *, once=None) -> None:
    """A persistent launch's program (`launch_kernel`'s): `grid`'s tiles' walks, each its program's at the
    tile's indices (`given`, `_tile_at`) where `live` holds, on the family's persist, its rings running on
    across them, its once streams (`mosaic.Walk.once`) its launch's `once` blocks a tile's, its producer
    lowered to `producer` (the floor its launch plans with): each tile's whole walk, its segments, prologue
    and read among it (`mosaic.Walk.persisted`)."""
    def tile(at: dict) -> mosaic.Walk:
        """The tile's walk, which a persistent launch's program returns."""
        walked = given(at)
        assert walked is not None, "a persistent launch's program returns its tile's walk"
        return walked

    def schedule(index):
        at = _tile_at(index, grid, grid_names)
        walked = tile(at)
        return Scheduled(live(at, arrays), walked.steps, walked.views, at, walked.once)

    def issue(_, at, walk, *, active):
        # A tile's steps store what they compute: nothing is left to finish.
        if active:
            tile(at).persisted(walk)

    def finish(*_, **__):
        pass

    family.persist(streams, (math.prod(grid),), schedule, issue, finish, consumers=1, axis="programs",
                   outputs=(), interpret=interpret, producer=producer, once=once)


def widest_layout(call: Call) -> mosaic.Family:
    """The bundle a launch whose walk waits on its own latency issues by, the solve's (`_solved`) and
    the own pairs' (`own_pairs.intra_own`): of the layouts the call's device takes
    (`bundles.layouts`), the first whose programs a multiprocessor holds most (`Family.programs`, a consumer
    role's), the call's own where none holds more. The solve's persistent programs walk a chunk at a time on
    their products' latency, one a multiprocessor beside a producer leaving its tensor cores idle: on an H100
    PCIe the 27B gated delta net's took 0.235 ms on warpgroup MMA's layout without a producer
    (`mosaic_sm90.FED`, two programs a multiprocessor) against 0.356 beside a producer, Qwen3-Next's 0.156
    against 0.240, where the states launch's walk took 0.187 beside a producer against 0.202 to 0.243
    without one (JS-fed5-h100-d82eeb171). The own pairs issue no products and walk their pairs on their
    loads' latency: beside a producer a GH200 held five of Kimi Linear's programs, 20 consumer warps, where
    fla's token-parallel diagonal holds 32 (their plans, row 5260). Interpreted, the interpreted target's
    (`issued`)."""
    if call.interpret:
        return call.family
    layouts = bundles.layouts(call.target.generation, bundle_dtype(call.given.dtype), scoped=True)
    return max((call.family, *layouts), key=lambda layout: layout.programs(1))


def _solved_resources(call: Call, *, keeps: bool, applies: bool, narrow: bool) -> tuple:
    """`_solved`'s model FLOPs a tile, held tiles, staging tiles and landings: those of its keys' products
    and the inverse's doubling, and where it `applies` the inverse, of its application to each key and value
    block (`narrow` where a value tile is narrower than a block, `Call.value_block`)."""
    chunk = call.chunk
    width, value_width = call.width, call.value_width
    held = dataclasses.replace(call.held, rows=call.rows)
    # The keys' products and the inverse's doubling, then the inverse against each key and value block.
    model = (2 * chunk * chunk * width + _inverse_flops(chunk)
             + (2 * chunk * chunk * (width + value_width) if applies else 0))
    # The keys' products' sum and the system's pairs; then the doubling's inverse, power and product, beside
    # the masks (an fp32 call's merges split the inverse and the power into their parts); then the inverse
    # held beside a block's product, its decay and its keys or values.
    # The keys' products `k kᵀ` (the keys read transposed); the inverse against the scaled values and keys,
    # in turn (`algebra.weighted`'s 'apply_u', 'apply_w').
    keyed = product_fragments(call, (call.given, chunk, call.block), (call.given, call.block, chunk),
                              rhs_transposed=True)
    applied = largest_live_set(
        product_fragments(call, (held, chunk, chunk), (held, chunk, call.value_block)),
        product_fragments(call, (held, chunk, chunk), (held, chunk, call.block)))
    held_tiles = Held(phases=(
        [f32(chunk, chunk)] * 2 + keyed,
        _doubling_held(call),
        *([[f32(chunk, chunk)] + [f32(chunk, call.block)] * 2 + held_tile(call.given, chunk, call.block)
           + applied] if applies else [])))
    # The inverse's application stages in the doubling's merge tiles where they are its form (an fp32 call's
    # bf16 parts, a block a chunk wide), done by then: apart, an fp32 call's launch took 242864 bytes of
    # shared memory, past an H100's block (SE-family-h100-e0de17766).
    merging = _merges(call)
    reused = (held.parts > 1 and merging[0][0].dtype == held.stored and call.block == chunk)
    staging = merging if reused or not applies else (*merging, staging_tiles(held, (chunk, chunk))[0],
                                                     staging_tiles(held, (chunk, call.block))[0])
    if narrow:
        staging = (*staging, staging_tiles(held, (chunk, call.value_block))[0])
    landing = {"square": held.landing(chunk, chunk)} if keeps else {}
    if applies:
        landing["block"] = held.landing(chunk, call.block)
    if narrow:
        landing["values"] = held.landing(chunk, call.value_block)
    return model, held_tiles, staging, landing


@lowered_once
def _solved(k, v, hi, lo, beta, taken, call: Call, *, keeps: bool = True, applies: bool = True, reads=None):
    """`(a [R, HV * C], w [R, HV * Dk], u [R, HV * Dv])` as `call.held` of each chunk and value head under a
    decay a head, fla's kkt_solve and recompute_w_u in one program (FlashQLA's first kernel): the keys'
    products (`algebra.keyed`) inverted by doubling on the chunk's tile (`algebra.doubled`, its merges in
    fp16 in a 16-bit call, `_merges`), stored less its unit diagonal (`a`, the backward's), and applied in
    registers to the decayed write-gated keys and the write-gated values (`algebra.weighted`), the inverse
    staged once for every block's product: one launch's tiles and one load of the keys, where two launches
    stored and loaded the inverse between them. Where it `keeps` no inverse (a forward no backward reads,
    `a` None), its store's landing tile goes: an A100's launch then holds two programs a multiprocessor
    (an inverse's 8 KB past half its shared memory kept it at one, SE-family-a100-0c8018352). Where it
    `applies` none, `(a,)` alone, which `_weighted` applies (`_solves_apart`). Under an erase along reads of
    their own (`reads` `[R, H * Dk]`, `chunk_forward.forward`'s), the system's rows and the weights are the
    reads' (`b k^T`, `w = X (b beta exp2 g)`), streamed beside the keys."""
    chunk = call.chunk
    reading = reads is not None
    # The system's rows and the weights' operand: the reads where the call takes them, else the keys.
    rows_of = "reads" if reading else "keys"
    call = dataclasses.replace(call, family=widest_layout(call))
    width, value_width, family = call.width, call.value_width, call.family
    # The values a tile narrower than a block (`Call.value_block`): their own staging and landing.
    narrow = applies and call.value_block != call.block
    held = dataclasses.replace(call.held, rows=call.rows)

    def program(at, *refs, streams, staging, landing):
        k_ref, refs = refs[0], refs[1:]
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        v_ref, rest = (refs[0], refs[1:]) if applies else (None, refs)
        hi_ref, lo_ref, beta_ref, column_hi_ref, column_lo_ref, _taken_ref, *outputs = rest
        a_ref, w_ref, u_ref = ((*outputs, None, None) if not applies else outputs if keeps
                               else (None, *outputs))
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        keyed = h // call.group * width
        views = stream_views(keys=call.given.views(k_ref, row, chunk, keyed, width),
                             **({"reads": call.given.views(reads_ref, row, chunk, keyed, width)}
                                if reading else {}),
                             **({"values": call.given.views(v_ref, row, chunk, h * value_width, value_width)}
                                if applies else {}))
        vectors = {"gate": hi_ref, "low": lo_ref, "write": beta_ref, "column_gate": column_hi_ref,
                   "column_low": column_lo_ref}
        streamed = family.copies_vectors
        if streamed:
            # The chunk's vectors streamed with its tiles, loaded a tile ahead (`vector_views`).
            views |= vector_views(n, h, **vectors)
        # The doubling's merges, then the inverse's and a block's tiles where they are not the merges', then a
        # value tile's where it is narrower than a block (`Call.value_block`).
        merges, applied = staging[:3], list(staging[3:])
        values_tile = applied.pop() if narrow else None
        lower_tile, scaled_tile = applied if applied else merges[:2]

        def read(refs):
            """The vectors as a row's (gates, lows, writes) and a column's (gates, lows), from their streams'
            slots or from global memory."""
            refs = {name: refs[f"{name}0"] if streamed else ref.at[h, span] for name, ref in vectors.items()}
            return ([family.rows_of(refs[name]) for name in ("gate", "low", "write")],
                    [family.columns_of(refs[name]) for name in ("column_gate", "column_low")])

        def step(index, slots, carry, accumulators, loaded=None):
            del index
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            (gate, low, betas), columns = found

            def block(name, c):
                return stream_tile(slots, name, call.given, columns=pl.ds(c * call.block, call.block))

            # The key blocks' products into one accumulator: an accumulator a block, an H100's solve at keys
            # 256 wide spilled 224 bytes a thread (wide-sm90 at 8d1145e66).
            product = Issuer(call).summed([("intra", block(rows_of, c), block("keys", c).T)
                                           for c in range(width // call.block)])
            system = algebra.keyed(product, gate, low, betas, *columns)
            merging = _merging(merges, call)
            # Its merges of their supports alone where its issuer takes one (mma.sync's), none formed else.
            lower = algebra.solved(system, merging, supported=merging.supported if merging.supports else None)
            if keeps:
                held.store(a_ref, lower, row, chunk, h * chunk, chunk, family=family, smem=landing["square"])
            if not applies:
                return carry, accumulators
            # The inverse staged once (the first set) for every block's product, a block staged in the
            # second: `Issuer` keeps a staged value for the products after it that take it.
            sets = [lower_tile, scaled_tile]
            issue = Issuer(call, {"apply_u": sets if values_tile is None else [lower_tile, values_tile],
                                  "apply_w": sets})
            vb = call.value_block
            for c in range(value_width // vb):
                values = stream_tile(slots, "values", call.given, columns=pl.ds(c * vb, vb))
                u = algebra.weighted("apply_u", lower, values.value().astype(held.dtype), betas, issue)
                held.store(u_ref, u, row, chunk, h * value_width + c * vb, vb, family=family,
                           smem=landing["values" if narrow else "block"])
            decay = lax.broadcast_in_dim(algebra.raised(gate, low), (chunk, call.block), (0,))
            for c in range(width // call.block):
                w = algebra.weighted("apply_w", lower, block(rows_of, c).value().astype(held.dtype), betas,
                                     issue, decay)
                held.store(w_ref, w, row, chunk, h * width + c * call.block, call.block, family=family,
                           smem=landing["block"])
            return carry, accumulators

        return mosaic.Walk(views, step, prologue=None if streamed else lambda: read(None))

    out_type = (held.shape(call.heads * width), held.shape(call.heads * value_width)) if applies else ()
    if keeps:
        out_type = (held.shape(call.heads * chunk), *out_type)
    model, held_tiles, staging, landing = _solved_resources(call, keeps=keeps, applies=applies, narrow=narrow)
    inputs = (k, *((reads,) if reading else ()), *((v,) if applies else ()), hi, lo, beta, hi, lo, taken)
    solved = launch_kernel(program, call, out_type=out_type, grid=(call.chunks, call.heads),
                           grid_names=("chunks", "heads"),
                           blocks=stream_blocks(keys=((chunk, width), call.given),
                                                **({"reads": ((chunk, width), call.given)}
                                                   if reading else {}),
                                                **({"values": ((chunk, value_width),
                                                               call.given)} if applies else {}))
                           | vector_blocks(call, "gate", "low", "write", "column_gate", "column_low"),
                           stages=1, live=chunk_liveness(len(inputs) - 1), steps=1, model=model,
                           held=held_tiles, staging=staging, landing=landing,
                           persistent=solve_persistent(call), reduces=False)(*inputs)
    return solved if keeps else (None, *solved)


def _solves_apart(call: Call) -> bool:
    """Whether a decay a head's solve leaves its inverse's application to `_weighted`: where the doubling's
    merges take multiple fp32 parts (`_merged`, bf16 parts on wgmma) or fp32 TF32 on `mma.sync`
    (`Family.operands_in_registers`). Beside the application's tiles the solve spilled on H100
    (fast32-sm90 at 09bfe984c) and exceeded 99 KB SMEM on consumer mma.sync GPUs (sm86/sm89/sm120, row 8569),
    while 1-part TF32 on `tcgen05` (B200) stays fused and spill-free."""
    return _merged(call).parts > 1 or not solve_persistent(call)


def whole_blocks(width: int, block: int) -> list[int]:
    """The widths a row of `width` steps through a whole number of `block`s at a time, widest first, each
    dividing it: a row's every block staged whole (192 columns of 64-column blocks take 192 or 64, never
    96, which cuts a 64-column swizzle)."""
    return [each for each in range(width, 0, -block) if width % each == 0 and each % block == 0]


def fitting_block(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple], widest: int,
                  unit: int) -> int:
    """A launch's block of a row it takes a block at a time: the widest whole number of `unit`s dividing
    `widest` (`whole_blocks`) whose register model (`held(block)`, `Held`, beside its addresses into its
    staging and landing tiles there, `staged(block)`) fits a consumer thread's registers
    (`Family.registers`), as the launch states them; `unit` where none does, which the launch then
    refuses."""
    family = call.family
    return next((block for block in whole_blocks(widest, unit)
                 if held(block).registers(family, addressed(*staged(block))) <= family.registers(1)), unit)


def key_block(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
              streamed: Callable[[int], dict] | None = None, *, contracted: bool = False,
              reducing: int = 0, after_walks: tuple = ()) -> int:
    """A launch's key block under a decay a key dimension, whose prefix, decays and gated keys it
    holds a block at a time in fp32: from the widest of the family's depths for 16-bit operands
    (`Family.depths`) down to the narrowest columns a staged operand takes (`key_blocks`: its depth's where
    the launch's products contract over the key block or it issues none, `contracted`), the widest that fits
    a thread's registers (`fitting_block`); where the launch walks its key blocks and
    streams a block at a time (`streamed(block)`, its walked streams there), the block a multiprocessor holds
    most programs of (`_planned_launch`, at its register model and its shared memory), the widest of those.
    Its walks wait on their products' latency: the intra launch's 248 registers a thread and 143 KB held an
    H100 at one program a multiprocessor, its schedulers without a warp to issue 64% of its cycles
    (kda-ncu2-h100-bc481d7de). A launch whose roles reduce across their warps implicitly counts their
    `reducing` share of scratch (`resources.Scope.reducing_warpgroups`), and its staging read past its walk
    (`after_walks`, `launch_kernel`'s) where it has any."""
    if streamed is None:
        return fitting_block(call, held, staged, call.family.depths(jnp.bfloat16)[0],
                             _key_unit(call, contracted=contracted))
    resident = functools.partial(_resident, call, held, staged, streamed, reducing=reducing,
                                 after_walks=after_walks)
    # Where no block holds a program, the narrowest, as `fitting_block` falls back: the widest, which the
    # register-unchecked gate compiled, spilled 2784 bytes where the narrowest's need was the question
    # (row 5298, jsf-sm100-redgreen).
    return max(key_blocks(call, contracted=contracted),
               key=lambda block: (resident(block), block if resident(block) else -block))


def _key_unit(call: Call, *, contracted: bool) -> int:
    """The narrowest key block a launch takes: a product's depth where its products contract over the key
    block or it issues none (`Family.narrowest_depth`), else the narrowest columns a staged operand takes
    (`Family.narrowest_columns`: tcgen05's 32, a 64-row product's N split between two lane groups). Kimi
    delta attention's intra walk at tcgen05's 32 held one program a multiprocessor at 240 registers, its
    scores and system two launches, where at 16 an H100's merged walk holds two (180 registers)."""
    family = call.family
    narrowest = family.narrowest_depth(jnp.bfloat16) if contracted else family.narrowest_columns(jnp.bfloat16)
    # Its values laid in the family's layouts, whose column atom a block fills whole (`Issuer.atom_columns`:
    # a sub-chunk's mma.sync rows, `intra.sub_chunked`, tile 32 columns).
    return max(narrowest, family.atom_columns)


def key_blocks(call: Call, *, contracted: bool = False) -> list[int]:
    """The key blocks a walk under a decay a key dimension may take (`key_block`), each dividing the keys,
    widest first."""
    widest, unit = call.family.depths(jnp.bfloat16)[0], _key_unit(call, contracted=contracted)
    return [block for block in whole_blocks(widest, unit) if call.width % block == 0]


def launch_fits(call: Call, held: Held, staged: tuple, blocks: dict, *,
                swizzles: dict[str, int] | None = None) -> bool:
    """Whether a launch fits its GPU one stage deep: its consumer thread's registers (`held`, beside its
    addresses into its staging and landing tiles, `staged`) within a thread's (`Family.registers`), and its
    streams' `blocks` one deep (at their `swizzles` where given) beside that staging and landing within a
    block's shared memory (`generation.shared_budget`), its bytes the launch's own (`shared_allocation`, as
    `launch_kernel` lays it)."""
    staging, landing = staged
    _, scope, _, _ = shared_allocation(call, blocks, staging, landing, swizzles=swizzles)
    registers = held.registers(call.family, addressed(staging, landing))
    return (resources.shared_bytes(call.family, scope(1)) <= generation.shared_budget(call.target)
            and registers <= call.family.registers(1))


def key_block_holds(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
                    streamed: Callable[[int], dict], *, contracted: bool = False, reducing: int = 0) -> bool:
    """Whether a walk under a decay a key dimension holds a program a multiprocessor at any of its key
    blocks (`key_block`'s, `_resident`, its roles' `reducing` share of scratch counted): a launch's form a
    plan may take only where it does (the KDA forward's anchored own pairs, `anchored.step`)."""
    return any(_resident(call, held, staged, streamed, block, reducing=reducing)
               for block in key_blocks(call, contracted=contracted))


def _resident(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
              streamed: Callable[[int], dict], block: int, *, reducing: int = 0,
              after_walks: tuple = ()) -> int:
    """The programs a multiprocessor holds of a walk at key block `block` (`_planned_launch`, at its register
    model and its shared memory, its `reducing` warpgroups' scratch and its staging read past its walk,
    `after_walks`, counted), none past a thread's registers or the device's block budget."""
    family = call.family
    staging, landing = staged(block)
    registers = held(block).registers(family, addressed((*staging, *after_walks), landing))
    if registers > family.registers(1):
        return 0
    _, scope, _, _ = shared_allocation(call, streamed(block), staging, landing, reducing=reducing,
                                       after_walks=after_walks)
    found = _planned_launch(call, resources.Launch(scope, 1, registers, floor=1, most=1))
    return found.programs if found and found.shared <= generation.shared_budget(call.target) else 0


def _doubling_held(call: Call) -> list:
    """A chunk's inverse by doubling as a thread holds it (`algebra.doubled`): the inverse and a level's merge
    products beside the masks, merges in parts (`_merged`) splitting their operands into them; the system,
    staged negated for the merges, held no longer. The merges stage both operands through the issuer's
    shared buffers (`_merging`) on every family. On tcgen05, whose products accumulate in tensor memory (no
    `Family.takes_register_left` among its families), the masked first result is staged before the second
    merge and read back after it, the inverse beside one result: counted three tiles there, the model stated
    180 registers for Kimi delta attention's solve and 186 for the 27B gated delta net's where ptxas held
    them spill-free at 128 and 144. On wgmma and mma.sync, which accumulate in registers, a third tile is the
    measured need: counted two, the 27B's stated 146 and 176 on sm90 and sm80 where ptxas needed 152 and 192
    (jsf-allcomp at d1398afdffa, jsf-solve-new, jsf-solve-new2). Two parts (`FAST_PARTS`, one accumulator in
    place, `Issuer`) hold one operand's at a time: both at once stated 264 registers for a ranged bf16 call's
    solve apart, which ptxas held spill-free at 255 on an H100 and an A100 (fast32e at cdcd620ef); three
    parts, each product its own accumulator, both (as one, an fp32 call's solve spilled 1588 bytes a thread on
    an H100, gaps4 at 97e2852bf)."""
    chunk = call.chunk
    merged = _merged(call)
    held = 1 if merged.parts == FAST_PARTS else 2
    tiles = 3 if call.family.takes_register_left else 2
    return ([f32(chunk, chunk)] * tiles + masks(chunk, chunk) * 2
            + (held_tile(merged, chunk, chunk) * held if merged.parts > 1 else []))


def product_results(call: Call) -> str:
    """Where a launch's products leave their results, which its register models price: 'fragments' where
    they also read their operands from registers (mma.sync's), 'tensor' where they accumulate in tensor
    memory and are read out (tcgen05's), else 'registers' (warpgroup MMA's, its accumulators in registers)."""
    if call.family.operands_in_registers:
        return "fragments"
    return "tensor" if call.family.tensor_columns(call.chunk, 1) else "registers"


class Walked[C: tables.Column](NamedTuple):
    """A sequence's row of the template's walks' table `[N, 5]` (`chunk_forward._layout`), its one
    declaration: its first chunk and its chunks, the row whose memory it enters and leaves, and whether it
    takes that memory and gives it back (1 or 0; `chunked_launch.Span`'s `takes` and `gives`, its row's
    where it begins and ends its row). `C` is its columns' arrays: the host's table, or a kernel's scalar
    loads of its row (`tables.unpacked`)."""

    first: C
    chunks: C
    row: C
    takes: C
    gives: C


def sequence_live(table: int) -> Callable:
    """A walk's program's liveness (`launch_kernel`'s `live`): its sequence's chunks past zero
    (`Walked.chunks`), its walks' table its launch's `table`-th operand."""
    count = tables.column(Walked, "chunks")
    return lambda at, refs: refs[table][at["sequences"], count] > 0


def fp32_operand(call: Call) -> Operand:
    """The form of the launches' fp32 gradients between them: one fp32 part, a row a token."""
    return Operand(call.rows, 1, jnp.dtype(jnp.float32))


def finished_form(call: Call, once: bool) -> Operand:
    """The form a launch stores a gradient it finishes in: the operands' given form where it stores it
    `once`, nothing added to it after, and they are given whole, as the backward returns it; else fp32
    (`fp32_operand`), which a later sum or the parts take. The one rule of the backward's finished stores:
    the queries' and keys' sums (`mainloop_backward._query_key`, Kimi delta attention's
    `own_pairs.key_pairs_own`), the gated values' (`mainloop_backward._local_values`) and Kimi delta
    attention's values' (`key_backward._key_values_back`). Stored
    fp32, each was rounded in XLA: Nemotron-H 30B's 38 us of an A100's training, Kimi Linear's 100 of its
    training's 1723 MB of XLA traffic and its three fp32 parts' sum (rows 5668, 5260, 11955)."""
    return call.given if once and call.given.parts == 1 else fp32_operand(call)


def _weighted_held(call: Call, block: int) -> Held:
    """`_weighted`'s consumer thread at key block `block`: under the delta rule the inverse beside a value
    block's product; its decay and its keys or values; under a decay a key dimension the key block's prefix,
    its range decay's two terms (`algebra.range_decay`, as `between`'s) and its decayed write too.
    The decayed keys alone (`recurrence_decayed_keys`, no delta rule) hold no inverse, which no step reads."""
    chunk = call.chunk
    held = dataclasses.replace(call.held, rows=call.rows)
    # Under a decay a key dimension with the delta rule, a value block's steps before the key blocks': the
    # inverse, a value tile, its write-gated fp32 copy beside the product's accumulator and fragments (an
    # H100's ptxas asked 58 registers of the 48 its residency left with the gated copy unstated,
    # jsf-kdaintra6).
    vb = call.value_block
    # The key block's last-token prefix, a column's vector a limb, read before the step's wait and held
    # through its value block's product (`_weighted`): a column vector's lanes hold its columns as a
    # 32-row tile's (`f32(32, n)`, the output's and the states' column vectors).
    valued = ([held_tile(held, chunk, chunk) + held_tile(call.given, chunk, vb) + [f32(chunk, vb)] * 2
               + product_fragments(call, (held, chunk, chunk), (held, chunk, vb))
               + [f32(32, block)] * call.prefix_limbs]
              if call.per_key and call.delta else [])
    return Held(phases=(
        *valued,
        held_tile(held, chunk, chunk) * call.delta + [f32(chunk, call.block)] * 2
        + held_tile(call.given, chunk, call.block)
        + [f32(chunk, block)] * (3 + call.prefix_limbs) * call.per_key
        # The inverse against the scaled values and keys in turn, the delta rule's alone (`algebra.weighted`).
        + (largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, vb)),
            product_fragments(call, (held, chunk, chunk),
                              (held, chunk, block if call.per_key else call.block)))
           if call.delta else []),))


def _last_prefix(call: Call, prefix_refs: tuple, row, column, keyed: int) -> tuple:
    """`_weighted`'s key block's last token's prefix, a column's vector a limb from `column` on, read from
    global memory ahead of its step's slots' wait, its latency the wait's: read after the values' weights,
    the next instruction waited on it, 3% of a GH200's Kimi Linear weighted launch's samples (M-JS-272)."""
    ends = pl.ds(column, keyed)
    return tuple(call.family.columns_of(ref.at[row + call.chunk - 1, ends]) for ref in prefix_refs)


@building(lambda launch: ("recurrence_weighted", "recurrence_decayed_keys"))
def _weighted(k, v, a, prefix: tuple, beta, taken, call: Call):
    """`(w [R, HV * Dk], u [R, HV * Dv])` as `call.held` (`algebra.weighted`): the inverse against the decayed
    write-gated keys and against the write-gated values, under the decay's `prefix` (`chunk_forward._Run`'s);
    under a decay a key dimension `(w, u, the keys decayed to their chunk's end [R, HV * Dk])` as `call.held`
    (`algebra.key_decayed_write`, which the memory takes), and the decayed keys alone without the delta rule
    (`a` None). There a step takes a key block and a value block (the longer row's blocks alone past the
    shorter's), the inverse and the write gates loaded once a chunk for both where the family holds once
    streams apart (`mosaic.Walk.once`), as fla_kda's recompute_w_u (fla-core 0.5.2) forms w and u in one
    program: formed beside the key walk's first step, the values' products held an H100 thread at 248
    registers and one program a multiprocessor (kda-ncu-h100-1170e4d25); a launch of their own read the
    inverse and the write gates again, its 75 us beside the walk's 239 on an A100 against recompute_w_u's
    208 (M-JS-212); their steps before the keys', the inverse reloaded every step and the idle row's blocks
    copied at their clamped index (#3761's review)."""
    chunk = call.chunk
    width, value_width, family = call.width, call.value_width, call.family
    held = dataclasses.replace(call.held, rows=call.rows)
    # Under a decay a key dimension a walk of the key blocks, the block a multiprocessor holds most programs
    # of (`key_block`): streaming every block at once, the launch held one program at 132 KB on an H100 with
    # 104 registers' need (kda-kernels2 at bc481d7de).
    keyed = (key_block(call, functools.partial(_weighted_held, call),
                       functools.partial(_weighted_staged, call),
                       functools.partial(_weighted_streamed, call)) if call.per_key else call.block)
    # Under a decay a key dimension with the delta rule, the call's value block beside each step's key block:
    # as many narrow value blocks as key blocks ran Kimi Linear's 6.5% slower on a GH200 (M-JS-264b).
    key_steps = width // keyed if call.per_key else 1
    vb = call.value_block
    value_steps = value_width // vb if call.per_key and call.delta else 0
    steps = max(key_steps, value_steps)
    # The inverse and the write gates loaded once a chunk where the family holds once streams apart.
    once = _weighted_once(call)

    def program(at, k_ref, v_ref, a_ref, *refs, streams, staging, landing):
        prefix_refs, (beta_ref, _taken_ref, *outs) = refs[:len(prefix)], refs[len(prefix):]
        n, h = at["chunks"], at["heads"]
        row = n * chunk
        streamed = family.copies_vectors
        views, read = _weighted_views(call, (k_ref, v_ref, a_ref, prefix_refs, beta_ref), n, h,
                                      (key_steps, value_steps))
        walked = {name: view for name, view in views.items() if name not in once}

        def weighted_values(slots, betas, issue, c: int, columns=None) -> None:
            """Value block `c`'s weights, the inverse against its write-gated values (`algebra.weighted`'s
            'apply_u'), stored."""
            tile = stream_tile(slots, "values", call.given, columns=columns).value()
            inverse = stream_tile(slots, "inverse", held)
            u = algebra.weighted("apply_u", inverse, tile.astype(held.dtype), betas, issue)
            held.store(outs[1], u, row, chunk, h * value_width + c * vb, vb, family=family,
                       smem=landing["values"])

        def step(index, slots, carry, accumulators, loaded=None, *, keys: bool = True, values: bool = True):
            """A step: under a decay a key dimension its value block (where `values`) and its key block
            (where `keys`), else every block of both."""
            key_step = call.per_key and keys
            last = _last_prefix(call, prefix_refs, row, h * width + index * keyed, keyed) if key_step else ()
            # Every slot waited for each step, the values' too, which the first step alone reads: a load no
            # step waits for leaves its barrier's phases unobserved (the interpreter refuses it).
            slots.acquire_all()
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            betas, halves = found
            # The inverse, the write gates and the issuer under the delta rule, which a decay a head's call
            # of this launch always takes (`prepared`).
            applied, decay = None, None
            if call.delta:
                # A key block's own staging where it is narrower than a value block's.
                issue = Issuer(call, {"apply_u": staging[0], "apply_w": staging[-1]})
                inverse = stream_tile(slots, "inverse", held)
                applied = inverse, betas, issue

                # The values' weights, a value tile at a time (`Call.value_block`): under a decay a head
                # every tile of the whole row, under a key dimension's the step's own.
                if call.per_key and values:
                    weighted_values(slots, betas, issue, index)
                for c in range(0 if call.per_key else value_width // vb):
                    weighted_values(slots, betas, issue, c, pl.ds(c * vb, vb))
            if halves is not None:
                decay = lax.broadcast_in_dim(algebra.raised(*halves), (chunk, keyed), (0,))
            # Under a decay a key dimension the step's own key block (its streams' slots whole), else each.
            for c, block in (([(index, None)] if keys else []) if call.per_key
                             else [(c, pl.ds(c * keyed, keyed)) for c in range(width // keyed)]):
                tile = stream_tile(slots, "keys", call.given, columns=block).value()
                if call.per_key:
                    limbs = tuple(tile.value() for tile in limb_tiles(call, slots))
                    decay = algebra.raised(*limbs)
                    written = algebra.key_decayed_write(tile, limbs, last)
                    held.store(outs[-1], written, row, chunk, h * width + c * keyed, keyed,
                               family=family, smem=landing["keyed"])
                if applied is not None:
                    inverse, betas, issue = applied
                    w = algebra.weighted("apply_w", inverse, tile.astype(held.dtype), betas, issue, decay)
                    held.store(outs[0], w, row, chunk, h * width + c * keyed, keyed, family=family,
                               smem=landing["keyed" if call.per_key else "block"])
            return carry, accumulators

        return mosaic.Walk(walked, step, steps=steps, segments=_paired_segments(step, key_steps, value_steps),
                           once={name: view for name, view in views.items() if name in once},
                           prologue=None if streamed else lambda: read(None))

    values = value_width if call.delta else 0
    out_type = ((held.shape(call.heads * width), held.shape(call.heads * value_width)) * call.delta
                + (held.shape(call.heads * width),) * call.per_key)
    # Without the delta rule the inverse's place takes the keys, an operand no step reads: the model's
    # products, the inverse applied to the keys and values, none.
    model = 2 * chunk * chunk * (width + values) if call.delta else 0
    staging, landing = _weighted_staged(call, keyed)
    inputs = (k, v, k if a is None else a, *prefix, beta, taken)
    walked, held_once = _weighted_split(call, keyed, once)
    return launch_kernel(program, call, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"),
                         blocks=walked, once=held_once or None,
                         stages=(1, 2) if call.per_key else 1, live=chunk_liveness(len(inputs) - 1),
                         steps=steps, model=model, held=_weighted_held(call, keyed),
                         staging=staging, landing=landing,
                         # The decayed keys alone a kernel of their own, apart from the delta rule's in a
                         # training call that forms both: one name, its two modules were read as one, the
                         # one that spilled (8 bytes at every stage depth on a B200) unseen by the gate.
                         name=None if call.delta else "recurrence_decayed_keys",
                         # A key block's walk a program a tile: persistent, it stated 1.5x its model's FLOPs.
                         persistent=not call.per_key,
                         swizzles=_weighted_swizzles(call, keyed))(*inputs)


def _weighted_views(call: Call, refs: tuple, n, h, steps: tuple[int, int]) -> tuple[dict, Callable]:
    """`_weighted`'s streams' views at chunk `n` and value head `h` of its keys', values', inverse's,
    prefix's and write gates' refs (`refs`), and the read of its row's vectors: under a decay a key
    dimension a key block and a value block a step (`steps`, the rows' block counts: the shorter row held at
    its last block past them), else the keys and values whole; the inverse whole; the write gates and a
    decay a head's prefix streamed with the tiles where the family copies vectors (`vector_views`, a tile
    ahead), else read from global memory (`read(None)`)."""
    key_steps, value_steps = steps
    k_ref, v_ref, a_ref, prefix_refs, beta_ref = refs
    chunk, width, value_width, family = call.chunk, call.width, call.value_width, call.family
    row, span = n * chunk, pl.ds(n * chunk, chunk)
    given = {"keys": call.given.views(k_ref, row, chunk, h // call.group * width, width)}
    if call.per_key:
        given.update(limb_views(call, prefix_refs, row, chunk, h * width, width))
    held = dataclasses.replace(call.held, rows=call.rows)
    whole = {"inverse": held.views(a_ref, row, chunk, h * chunk, chunk)} if call.delta else {}
    values = call.given.views(v_ref, row, chunk, h * value_width, value_width)
    if call.delta and not call.per_key:
        whole.update(values=values)
    def at(blocks: int):
        """A row of `blocks` blocks' index at step `i`, held at its last past them."""
        return (lambda i: (0, i)) if blocks >= max(steps) else (lambda i: (0, jnp.minimum(i, blocks - 1)))

    views = {**stream_views(at(key_steps), **given), **stream_views(lambda i: (0, 0), **whole)}
    if value_steps:
        views |= stream_views(at(value_steps), values=values)
    vectors = {**({"write": beta_ref} if call.delta else {}),
               **({} if call.per_key else dict(zip(("gate", "low"), prefix_refs, strict=True)))}
    streamed = family.copies_vectors
    if streamed:
        views |= vector_views(n, h, **vectors)

    def read(refs):
        """The write gates and a decay a head's prefix, a row's vectors, from their streams' slots or from
        global memory."""
        rows = {name: family.rows_of(refs[f"{name}0"] if streamed else ref.at[h, span])
                for name, ref in vectors.items()}
        return rows.get("write"), None if call.per_key else (rows["gate"], rows["low"])

    return views, read


def _paired_segments(step: Callable, key_steps: int, value_steps: int) -> tuple:
    """`_weighted`'s walk's segments where it walks a value row beside its key row (`value_steps`): both
    rows' blocks a step while both have one, then the longer row's alone (`step`'s `keys` or `values`
    false); none where it walks no values."""
    steps, both = max(key_steps, value_steps), min(key_steps, value_steps)
    if not value_steps:
        return ()
    if both == steps:
        return ((step, 0, steps),)
    alone = functools.partial(step, **{"keys" if value_steps > key_steps else "values": False})
    return ((step, 0, both), (alone, both, steps))


def _weighted_swizzles(call: Call, keyed: int) -> dict:
    """`_weighted`'s streams a block of their row (a tile slices only whole swizzle rows): the keys and a
    decay a key dimension's prefix, each part's widest swizzle at `keyed` columns, and the values at their
    block (`Call.value_block`) where it walks them."""
    walked: dict[str, int] = dict.fromkeys(("keys", *PREFIX_STREAMS), keyed)
    if call.per_key:
        walked["values"] = call.value_block
    return {part: resources.widest_swizzle(operand.stored, walked[name])
            for name, (_, operand) in _weighted_blocks(call, keyed).items() if name in walked
            for part in part_names(name, operand.parts)}


def _weighted_split(call: Call, keyed: int, once: tuple[str, ...]) -> tuple[dict, dict]:
    """`_weighted`'s streams' blocks at key block `keyed` (`_weighted_streamed`) split into those its walk
    steps through and those loaded `once`, its names its streams' own (`part_names`, `vector_blocks`, as
    `_weighted_once` builds them)."""
    streamed = _weighted_streamed(call, keyed)
    return ({name: block for name, block in streamed.items() if name not in once},
            {name: block for name, block in streamed.items() if name in once})


def _weighted_once(call: Call) -> tuple[str, ...]:
    """`_weighted`'s streams loaded once a chunk (`mosaic.Walk.once`): under a decay a key dimension with the
    delta rule, where the family holds once streams apart (`walks_once`), the inverse and the write gates
    every step reads alike; none else (a decay a head's launch walks one step)."""
    if not (call.per_key and call.delta and call.family.walks_once):
        return ()
    held = dataclasses.replace(call.held, rows=call.rows)
    return (*part_names("inverse", held.parts), *vector_blocks(call, "write"))


def _weighted_blocks(call: Call, keyed: int) -> dict:
    """`_weighted`'s streams' tiles by name, `(shape, operand)`: the keys and a decay a key dimension's prefix
    a key block (`keyed`) wide where it walks them (the keys whole under a decay a head), the inverse and the
    values whole."""
    chunk = call.chunk
    width = keyed if call.per_key else call.width
    given = {"keys": ((chunk, width), call.given)}
    if call.per_key:
        given.update(limb_blocks(call, chunk, width))
    if call.delta:
        given.update(inverse=((chunk, chunk), dataclasses.replace(call.held, rows=call.rows)))
    if call.delta:
        # The values whole under a decay a head; a value block a step beside the key blocks' under a key
        # dimension's (`Call.value_block`).
        values = call.value_block if call.per_key else call.value_width
        given.update(values=((chunk, values), call.given))
    return given


def _weighted_streamed(call: Call, keyed: int) -> dict:
    """`_weighted`'s walked streams at key block `keyed` (`_weighted_blocks`), its vectors' beside."""
    return stream_blocks(**_weighted_blocks(call, keyed)) | vector_blocks(
        call, *(("write",) if call.delta else ()), *(() if call.per_key else ("gate", "low")))


def _weighted_staged(call: Call, keyed: int) -> tuple:
    """`_weighted`'s staging tiles and landings at key block `keyed`: its products' staged operands where
    the delta rule takes them, a value tile's (`Call.value_block`) and a key block's, one set where they
    are as wide, and their landings: a value tile's, a block's and a key block's own only where it is one."""
    chunk, vb = call.chunk, call.value_block
    held = dataclasses.replace(call.held, rows=call.rows)
    widths = ((chunk, vb), (chunk, keyed if call.per_key else call.block))
    staging = staging_tiles(held, *dict.fromkeys(widths)) if call.delta else ()
    return staging, {"block": held.landing(chunk, call.block),
                     **({"values": held.landing(chunk, vb)} if call.delta else {}),
                     **({"keyed": held.landing(chunk, keyed)} if call.per_key else {})}


def table_held(held: Held, call: Call, table: Table | None, bv: int) -> Held:
    """`held` (a walk's `Held`) with its table's phase where it walks a forked call's (`Taking`, `Returning`):
    beside the memory carried, a key slice of the memory it takes up and of the entry write it adds, or of
    the gradient a stored slot gathered and its sum, the walk taking them a slice at a time."""
    if table is None:
        return held
    return dataclasses.replace(held, phases=(*held.phases, [f32(call.block, bv)] * 2))


def sequence_walk(call: Call, memory: Operand, name: str, entering: tuple, walked: tuple, step,
                  sequence: Walked[jax.Array], out, bv: int, *, landing, prefetch: Callable | None = None,
                  walkers: int = 1, producer: int | None = None, table: Callable | None = None) -> None:
    """A sequence's memory over `walkers` value blocks `bv` wide, one a consumer role beside one producer
    (`Tiles.walkers`): the memory each role takes, its columns of each key slice's tile `{name}{i}` of
    `memory` (`entering`, the opened streams and their views), zero where the `sequence` (`Walked`) takes
    none; the role's `step(role)` over its chunks of `walked` (the same, its value streams the roles'
    columns side by side); and the memory it gives written to each slice's view `out(role, i)` where it
    gives one, through `landing(role)` (a slice's shared tile, `_landed`, or where None one scoped
    after the walk, `final_memory_landing`) (`_states`', and `_reverse`'s from its last chunk). Where
    `prefetch(n)` is given, it loads chunk `n`'s own values from global memory (its prefix), a step ahead:
    each step issues the next chunk's loads before its own work and takes the ones the step before issued
    (`step(role)(n, slots, state, accumulators, loaded)`), so their latency is the step's, not on its path.
    Its producer lowers to `producer`, the floor its launch plans with (`launch_kernel`'s; where None
    `resources.producer_floor`). A forked call's walk takes a role's table (`table(role)`: `Taking`, or the
    reverse walk's `Returning`): before each step its memory as the table gives it, after it as the table
    keeps it, and at the walk's start the table opened where it opens."""
    family, slices = call.family, call.width // call.block
    (entered, entered_views), (chunks, views) = entering, walked
    start, count, kept, written = sequence.first, sequence.chunks, sequence.takes, sequence.gives

    def consumer(wg):
        # Each role's columns and tiles at static offsets (`mosaic.per_role`).
        mosaic.per_role(wg, walkers, walk)

    def walk(role, wg):
        stepped, tabled = step(role), None if table is None else table(role)
        if tabled is not None:
            tabled.opened()

        def taken_up(n, state):
            return state if tabled is None else tabled.before(n, state)

        def role_step(n, slots, state, accumulators, *loaded):
            state, accumulators = stepped(n, slots, state, accumulators, *loaded)
            return (state if tabled is None else tabled.after(n, state)), accumulators

        def walked_step(n, slots, carry, accumulators):
            return role_step(n, slots, taken_up(n, carry), accumulators)

        if (fetch := prefetch) is not None:
            last = start + count - 1

            def fetched_step(n, slots, carry, accumulators):
                state, loaded = carry
                # The memory a chunk takes up from its table before the next chunk's prefix is fetched, so
                # the fetched vectors live across the step alone: fetched first, they lived across the
                # table's reads too, and a B200's forked SSD forward spilled 60 bytes, none after (armada
                # 20261110175554-35d90e35, row 5376).
                state = taken_up(n, state)
                ahead = fetch(jnp.minimum(n + 1, last))
                state, accumulators = role_step(n, slots, state, accumulators, loaded)
                return (state, ahead), accumulators

            walked_step = fetched_step

        def taken(index, slots, carry, accumulators):
            del index, carry
            # A finite memory times zero where the sequence takes none (a select takes no scalar condition
            # over a tile in Mosaic GPU's warpgroup lowering).
            scale = jnp.where(kept > 0, 1.0, 0.0)
            return [stream_tile(slots, f"{name}{i}", memory, columns=pl.ds(role * bv, bv)).value() * scale
                    for i in range(slices)], accumulators

        # The streams a producer loads, or on a layout without one the role's own feed of them.
        state = family.walk(family.fed(entered, entered_views, 0, 1, wg), ((taken, 0, 1),),
                            [family.zeros((call.block, bv))] * slices, (), call.interpret)[0]
        carry = state if prefetch is None else (state, prefetch(start))
        carry = family.walk(family.fed(chunks, views, start, start + count, wg),
                            ((walked_step, start, start + count),), carry, (), call.interpret,
                            first=start)[0]
        state = carry if prefetch is None else carry[0]
        # The steps' stores left in flight (`walk_stores`) done reading their tiles before the program ends.
        family.store_wait(0)

        @pl.when(written > 0)
        def _():
            def store(smem):
                family.stored(list(state), [out(role, i) for i in range(slices)], smem=smem)

            if landing(role) is None:
                swizzling.run_scoped(store, plgpu.SMEM((call.block, bv), jnp.float32))
            else:
                store(landing(role))

    def streamed():
        family.stream(entered, entered_views, 0, 1)
        family.stream(chunks, views, start, start + count)

    family.scheduled(walkers, consumer, streamed, floor=producer)


def _roles_staged(staging: tuple, landing: dict, consumers: int) -> tuple[tuple, dict]:
    """`launch_kernel`'s staging and landing tiles for `consumers` roles: each once a role along a leading
    axis a role indexes (`role_tiles`) where more than one role shares the program."""
    if consumers == 1:
        return staging, landing
    return (jax.tree.map(lambda tile: plgpu.SMEM((consumers, *tile.shape), tile.dtype), staging),
            {name: ((consumers, *shape), dtype) for name, (shape, dtype) in landing.items()})


def role_tiles(staging, landing: dict, walkers: int):
    """A walk program's role's staging and landing tiles: `launch_kernel`'s, each along a leading axis of one
    tile a role where `walkers` roles share the program, the role's own (`ref.at[role]`)."""
    def of(role):
        if walkers == 1:
            return staging, landing
        return (jax.tree.map(lambda ref: ref.at[role], staging),
                {name: None if ref is None else ref.at[role] for name, ref in landing.items()})

    return of


def _write_staging(call: Call, bv: int) -> tuple:
    """A walk's staged right operands of its memory's prediction ('corrected': a key slice of the memory
    `[block, bv]`) and of its write ('write': the gated values `[C, bv]`, or the gated keys `[C, block]`
    in their form (`Call.write_keys`) where the gate takes the keys' side, which no prediction reads): one
    tile where they are one shape."""
    if call.gated_keys:
        return staging_tiles(call.write_keys, (call.pair, call.block))
    return staging_tiles(call.held, *dict.fromkeys(((call.block, bv), (call.chunk, bv))))


def final_memory_landing(call: Call, bv: int) -> tuple[dict, tuple]:
    """`sequence_walk`'s final memory's landing, a key slice `[block, bv]` fp32: `(landing, after)`, the
    launch's own tile (`landing['final']`) where its family's walks share its scope, else one the walk
    scopes after it (`after`, `launch_kernel`'s; `Family.walks_scoped`), which takes no more than the walk's
    tiles: an A100's states launch then holds two stages at two programs a multiprocessor."""
    final = ((call.block, bv), jnp.float32)
    return ({}, (final,)) if call.family.walks_scoped else ({"final": final}, ())


def _prefetched(call: Call, prefix: tuple, beta_ref, head, n) -> tuple:
    """`_states`' chunk `n`'s prefix under a decay a head: its last's halves as a block of the chunk's rows'
    vectors (`Call.pair`) and as a key slice's (`Call.block`: the memory's decay across the chunk), Mosaic
    GPU's warpgroup lowering bitcasting no scalar (which `algebra.raised` does), and each block of its rows'
    halves and, where `beta_ref` is given (without the delta rule), write gates, a tuple a block."""
    chunk, pair, family = call.chunk, call.pair, call.family
    last = n * chunk + chunk - 1
    spans = [pl.ds(n * chunk + b * pair, pair) for b in range(call.pair_blocks)]
    ends, memory = (tuple(jnp.full((rows,), ref[head, last]) for ref in prefix)
                    for rows in (pair, call.block))
    rows = tuple(tuple(family.rows_of(ref.at[head, span]) for ref in prefix) for span in spans)
    betas = None if beta_ref is None else tuple(family.rows_of(beta_ref.at[head, span]) for span in spans)
    return ends, rows, betas, memory


def _prefetched_ends(call: Call, prefix: tuple, head, n) -> tuple:
    """`_states`' chunk `n`'s prefix under a decay a key dimension: its last token's halves for each key
    slice, as the memory's rows' vectors (`Call.block`: the memory's decay across the chunk,
    `_gated_write`), loaded a step ahead (`sequence_walk`'s `prefetch`). Read in the step, after the
    memory's stores, their load was 14% of a GH200's Kimi Linear states launch's samples, the next
    instruction waiting on it (M-JS-272)."""
    family, last = call.family, n * call.chunk + call.chunk - 1
    return tuple(tuple(family.rows_of(ref.at[last, pl.ds(head * call.width + i * call.block, call.block)])
                       for ref in prefix) for i in range(call.width // call.block))


def _keys_gated_write(call: Call, slots, keys: Operand, values: Operand, loaded, state, issue, role: int,
                      bv: int, *, load_scale=None) -> list:
    """`_states`' step's memory where the write's gate takes the keys' side (`Call.gated_keys`): each key
    row gated by its write gate and decay to the chunk's end, in their form for the product
    (`Call.write_keys`), the values as they are (`algebra.keys_gated_carried`), from `loaded` (`_states`'
    prefetch, a step ahead)."""
    assert loaded is not None, "a decay a head's walk prefetches its prefix"
    (ending, ending_low), rows, betas, memory = loaded
    pair = call.pair
    gates = [algebra.range_decay((ending, ending_low), halves) * beta for halves, beta in zip(rows, betas,
                                                                                              strict=True)]
    decays = algebra.raised(*memory)[:, None]
    if load_scale is not None:
        decays = decays * load_scale
    return algebra.keys_gated_carried(
        state, lambda i, b: stream_tile(slots, "keys", keys, rows=pl.ds(b * pair, pair),
                                        columns=pl.ds(i * call.block, call.block)),
        lambda b: stream_tile(slots, "values", values, rows=pl.ds(b * pair, pair),
                              columns=pl.ds(role * bv, bv)),
        gates, [decays] * (call.width // call.block), call.write_keys.dtype, issue, issue.summed)


def _gated_write(call: Call, corrected, loaded, *, load_scale=None) -> tuple:
    """`_states`' step's write gated to its chunk's end and each key slice's decay `[block, 1]` across the
    chunk, from `loaded` (`_states`' prefetch, a step ahead): under a decay a key dimension the corrected
    values as they are and each slice's rows' decays at the chunk's last token (`_prefetched_ends`); under
    one a head the chunk's write gated by `algebra.scalar_write` and its last prefix, a row's vector each
    slice's rows take (`_prefetched`)."""
    slices = call.width // call.block
    assert loaded is not None, "a states walk prefetches its prefix"
    if call.per_key:
        decays = [algebra.raised(*limbs)[:, None] for limbs in loaded]
        return corrected, decays if load_scale is None else [d * load_scale for d in decays]
    # One block of rows: a call whose chunk is its pairs' (`Call.pair`), its values gated.
    (ending, ending_low), ((gate, low),), _, memory = loaded
    decays = algebra.raised(*memory)[:, None]
    if load_scale is not None:
        decays = decays * load_scale
    return algebra.scalar_write(corrected, ending, gate, ending_low, low), [decays] * slices

def _last_write(call: Call, keys: Operand, k_ref, row, final_token, key_columns, columns, gated) -> tuple:
    """`algebra.carried`'s `last` for a chunk at `row` whose last real token is its `final_token`-th: that
    token's key slices as rows' vectors (its parts' rows summed, exactly, from `key_columns` on), its gated
    write's row as a column's (`columns`, `column_sums`), and its row, held to the fp32 recurrence outside the
    write product, as the portable math peels it (`_peeled_chunk_inputs`). A chunk past its document's end
    holds zeros after its tokens: its last slot's write left the last real one in the product, 2.0 times the
    portable math's final memory from float64 under a steep decay (interpreted and on an
    H100)."""
    family = call.family

    def key_rows(i):
        views = keys.vectors(k_ref, row + final_token, key_columns + i * call.block, call.block)
        return product.whole([family.rows_of(view) for view in views])

    ends = family.iota(gated.shape, 0) == final_token
    return key_rows, columns(jnp.where(ends, gated, 0.0)), final_token


def _states_held(call: Call, values: Operand, keys: Operand, bv: int) -> Held:
    """What `_states`' consumer thread holds: the memory carried, its key slices in fp32, and the next
    chunk's prefix vectors (`prefetch`); a step's corrected and written values beside the values' block and
    a memory slice as a product's operand (and, where products read registers, a block of the weighted keys
    and of the keys); where the write's gate takes the keys' side (`Call.gated_keys`), a key block gated
    in fp32 and formed for its product (`Call.write_keys`) beside the values' block instead."""
    chunk, pair = call.chunk, call.pair
    held = call.held
    if call.gated_keys:
        # The memory, the last prefix's halves and each block's rows' halves and write gates (`_prefetched`).
        carried = [f32(call.width, bv)] + [f32(pair, 1)] * (2 + 3 * call.pair_blocks)
        gated = call.write_keys
        # The write's gate on the keys' rows (`algebra.keys_gated_carried`): a key block in fp32 and formed
        # for its product, beside the values' block as they are, and the product's own fp32 sum `[K_i, BV]`
        # before it joins the decayed memory slice: without it the model held a 128-wide value block that
        # spilled 520 bytes on an H100 (the resource gate's Nemotron-H 4B SSD forward alone).
        return Held(carried=carried, phases=([
            f32(pair, call.block), f32(call.block, bv), *held_tile(gated, pair, call.block),
            *held_tile(values, pair, bv),
            # A block's gated keys read transposed against its values (`keys_gated_carried`'s 'write').
            *product_fragments(call, (gated, call.block, pair), (values, pair, bv))],))
    # As the lowered peak counts it (jsf-states-held): the corrected and written values, the values' block,
    # a memory slice for the product, its fragments, the product's sums (a key block's, every block's where
    # a family's products overlap), and in parts (an fp32 call's) the split's remainder, the peeled last
    # write's row and column; under a decay a key dimension, its prefix and decay rows. Their row vectors
    # unstated, 63 registers against an H100's need of 96 on Nemotron-H 4B's fp32 forward.
    rows = 0 if call.per_key else (2 if call.delta else 3)
    carried = [f32(call.width, bv)] + [f32(chunk, 4)] * rows
    if call.per_key:
        # The next chunk's last prefix, a key slice's row a limb (`_prefetched_ends`), carried across the
        # step beside the one it reads (head review of 41be48b1a).
        carried += [f32(call.block, 4)] * (call.width // call.block * call.prefix_limbs)
    # In turn: the weighted keys against the memory slice, the delta rule's (`algebra.corrected`); the keys
    # read transposed against the corrected values (`algebra.carried`'s 'write').
    written = product_fragments(call, (keys, call.block, chunk), (held, chunk, bv))
    products = (largest_live_set(
        product_fragments(call, (held, chunk, call.block), (held, call.block, bv)),
        written)
                if call.delta else written)
    # The products' sums: a key block's, every block's where a family's products overlap, and where accurate
    # three-part products issue apart each term's fresh sum (`Issuer.apart`), as the output launch states
    # its: the lowered peak of an H100's fp32 write gate holds six (96 registers a 32-wide value block,
    # where two key blocks' were stated; ptxas took 180 against 158 stated, and at two walk roles 168
    # spilling 28 bytes, row 6233).
    apart = call.family.products_overlap and max(keys.parts, held.parts) > 2
    sums = (len(product.terms(keys.parts, held.parts)) if apart
            else 1 if call.per_key or not call.family.products_overlap else call.width // call.block)
    phase = ([f32(chunk, bv)] * 2 + held_tile(values, chunk, bv) + held_tile(held, call.block, bv)
             + products + [f32(call.block, bv)] * sums)
    if held.parts > 1:
        phase += [f32(chunk, bv), f32(call.block, 4), f32(32, bv)]
    if call.per_key:
        phase += [f32(call.block, 4)] * 7
    return Held(carried=carried, phases=(phase,))


@lowered_once
def _states(k, w, u, prefix: tuple, beta, h0, sequences, taken, call: Call, tiles: Tiles,
            table: Table | None = None):
    """`(h [chunks * HV * Dk, Dv], corrected [R, HV * Dv], final [B * HV * Dk, Dv], stored)`: the memory each
    chunk enters and the corrected values as `call.held`, and each row's final memory, fp32, each sequence's
    chunks in order over a value block (`algebra.corrected`, `carried`). Under the delta rule `u` is the
    weighted values and `w` the weighted keys (`_weighted`); without it (`w` None) `u` is the values, each
    chunk's write gated by `beta` (`algebra.weighted`'s identity inverse; on the keys' rows where
    `Call.gated_keys`, `algebra.keys_gated_carried`, the values themselves its corrected values, `u` returned
    for them, no copy stored) and nothing corrected. A decay a head gates each chunk's write to its end
    (`algebra.scalar_write`); under one a key dimension `k` is the keys decayed so (`_weighted`'s third) and
    the memory's rows take their own decays, each from the decay's `prefix` (`chunk_forward._Run`'s).
    `sequences` `[N, 5]` is each sequence's first chunk, its chunks, its row and whether it begins and ends
    its row; `h0` `[B * HV * Dk, Dv]` fp32 each row's initial memory. A program walks `tiles.walkers` value
    blocks of its sequence and head, one a consumer role, its keys and weighted keys streamed once for all of
    them. A forked call's `table` gives each chunk that takes a document up its memory and keeps each storing
    document's (`Taking`): its stored slots `[B * held * HV * Dk, Dv]` fp32 (`stored`, None for another call),
    which the backward reads where it takes up a stored final (`key_backward._first_decays`)."""
    chunk = call.chunk
    width, value_width, bv, family = call.width, call.value_width, tiles.block_v, call.family
    plain = (call.head_slope and call.unit_write and not call.delta and not call.per_key
             and call.held == call.given)
    # An ungated additive write updates every key/value rectangle independently (FLA chunk_fwd_h).
    # Fork table loads still use the full key head.
    key_width = call.block if plain and table is None else width
    walk_call = dataclasses.replace(call, width=key_width) if key_width != width else call
    slices, walkers, walked_width = key_width // call.block, tiles.walkers, bv * tiles.walkers
    held = dataclasses.replace(call.held, rows=call.rows)
    batch = h0.shape[0] // (call.heads * width)
    initial = Operand(h0.shape[0], 1, jnp.dtype(jnp.float32))
    delta = w is not None
    values = held if delta else call.given
    # The keys the memory takes: a key head's, or a value head's decayed to their chunk's end.
    keys, keyed = (held, 1) if call.per_key else (call.given, call.group)

    # Where the keys take the write gate, the corrected values are the values as given: none stored.
    stores_corrected = not (call.gated_keys or plain)

    def program(at, k_ref, w_ref, u_ref, *refs, streams, staging, landing):
        prefix_refs, (beta_ref, h0_ref, seq_ref, taken_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        table_refs, (h_ref, *outputs), stored_ref = program_refs(table, refs)
        corrected_ref, final_ref = outputs if stores_corrected else (None, *outputs)
        j, s, h = at["blocks"], at["sequences"], at["heads"]
        key_start = at['key_blocks'] * key_width if key_width != width else 0
        sequence = tables.unpacked(Walked, lambda i: seq_ref[s, i])
        row = sequence.row
        roled = role_tiles(staging, landing, walkers)

        def memory(base, i):
            return (base * call.heads + h) * width + key_start + i * call.block

        walked = j * walked_width
        chunks, entering = _state_streams(call, streams, k_ref, w_ref, u_ref, h0_ref, h, key_start, walked,
                                         key_width, walked_width, lambda i: memory(row, i), slices,
                                         keys, keyed, held, values, initial)

        prefetch = (functools.partial(_prefetched_ends, call, prefix_refs, h) if call.per_key
                    else functools.partial(_prefetched, walk_call, prefix_refs,
                                           None if delta or plain else beta_ref, h))
        # Each key slice's part of the memory and, where stored, the corrected values, a store each in flight.
        before_store = walk_stores(family, memory_stores(walk_call) + int(stores_corrected))

        def step(role):
            (staged, scratch), lands = roled(role)
            issue = Issuer(call, {"corrected": staged[0], "write": staged[-1]})
            column = walked + role * bv
            return functools.partial(_states_step, lands, issue, scratch, column, role)

        def _states_step(lands, issue, scratch, column, role, n, slots, state, accumulators, loaded=None):
            span = pl.ds(n * chunk, chunk)
            turned_loads = table_refs[1] if table is not None and table.turning is not None else None
            load_scale = turn_load_scale(turned_loads, n)
            for i, part in enumerate(state):
                memory_stored(walk_call, h_ref, part, i, memory(n, i), column, bv, lands, before_store)
            if call.gated_keys:
                return _keys_gated_write(call, slots, keys, values, loaded, state, issue, role, bv,
                                         load_scale=load_scale), accumulators
            tile = stream_tile(slots, "values", values, columns=pl.ds(role * bv, bv)).value()
            if delta:
                corrected = algebra.corrected(
                    tile, lambda i: stream_tile(slots, "w", held, columns=pl.ds(i * call.block, call.block)),
                    state, held.dtype, issue, state_scale=load_scale)
            elif plain:
                corrected = tile
            else:
                # A decay a key dimension's prefetch its prefix's alone (`_prefetched_ends`).
                betas = (family.rows_of(beta_ref.at[h, span]) if call.per_key or loaded is None
                         else loaded[2][0])
                written = algebra.weighted("apply_u", None, tile, betas, issue)
                corrected = algebra.corrected(written, None, state, held.dtype, issue)
            if stores_corrected:
                before_store()
                held.store(corrected_ref, corrected, n * chunk, chunk, h * value_width + column, bv,
                           family=family, smem=lands["corrected"], wait=False)
            gated, decay = _gated_write(walk_call, corrected, loaded, load_scale=load_scale)
            separate = (_last_write(call, keys, k_ref, n * chunk, taken_ref[n] - 1, h // keyed * width,
                                    column_sums(call, scratch), gated) if held.parts > 1 else None)
            state = algebra.carried(
                state, lambda i: stream_tile(slots, "keys", keys, columns=pl.ds(i * call.block, call.block)),
                gated, decay, held.dtype, issue, last=separate)
            return state, accumulators

        sequence_walk(walk_call, initial, 'initial', entering, chunks,
                      step, sequence,
                      lambda role, i: final_ref.at[pl.ds(memory(row, i), call.block),
                                                   pl.ds(walked + role * bv, bv)], bv,
                      prefetch=prefetch,
                      landing=lambda role: roled(role)[1].get('final'), walkers=walkers,
                      producer=call.producer(_states),
                      table=taken_by(table, table_refs, stored_ref, call, h, lambda role: walked + role * bv,
                                     bv, row, lambda role: roled(role)[1].get("table")))

    inputs = (k, k if w is None else w, u, *prefix, beta, h0, sequences, taken)
    launched, stored = stored_split(table, _states_launched(
        program, call, tiles, delta, keys, values, batch, sequences.shape[0], stores_corrected, table,
        walks=len(inputs) - 2, walk_call=walk_call)(*inputs, *(() if table is None else table.operands)))
    if stores_corrected:
        return (*launched, stored)
    assert jnp.dtype(u.dtype) == held.dtype, "the values as given are held so (`Call.gated_keys`)"
    h, final = launched
    return h, u, final, stored


def _state_streams(call, streams, k, w, u, h0, head, key_start, walked, key_width, walked_width,
                   first_row, slices, keys, keyed, held, values, initial):
    """A state's time stream and its single initial-memory stream for this key/value rectangle."""
    operands = {'keys': keys.views(k, 0, call.rows, head // keyed * call.width + key_start, key_width),
                'values': values.views(u, 0, call.rows, head * call.value_width + walked, walked_width)}
    if call.delta:
        operands['w'] = held.views(w, 0, call.rows, head * call.width, call.width)
    entering = {f'initial{i}': initial.views(h0, first_row(i), call.block, walked, walked_width)
                for i in range(slices)}
    operands, entering = stream_views(**operands), stream_views(**entering)
    return ((call.family.opened(streams['walked'], operands), operands),
            (call.family.opened(streams['once'], entering), entering))


def _states_launched(program, call: Call, tiles: Tiles, delta: bool, keys: Operand, values: Operand,
                     batch: int, sequences: int, stores_corrected: bool, table: Table | None, *, walks: int,
                     walk_call: Call):
    """`_states`' `program` launched (`launch_kernel`): its outputs (the memories, the corrected values where
    it stores them, the final memories, and a forked call's stored slots where its `table` holds any), its
    streamed blocks and its initial memories' at `tiles`, its staging and landing tiles (a stored slot's,
    `table_landing`) and what its final memories' landing waits after (`final_memory_landing`), its walk
    over `sequences` (its walks' table the `walks`-th operand, `sequence_live`) and its register model
    (`_states_held`, `table_held`)."""
    chunk = call.chunk
    width, value_width, walked_width = call.width, call.value_width, tiles.block_v * tiles.walkers
    bv = tiles.block_v
    held, initial = dataclasses.replace(call.held, rows=call.rows), Operand(batch * call.heads * width, 1,
                                                                            jnp.dtype(jnp.float32))
    out_type = (call.memories.shape(value_width),
                *((held.shape(call.heads * value_width),) if stores_corrected else ()),
                jax.ShapeDtypeStruct((batch * call.heads * width, value_width), jnp.float32),
                *table_stored(call, table, batch))
    blocks = stream_blocks(**({'w': ((chunk, width), held)} if delta else {}),
                           keys=((chunk, walk_call.width), keys),
                           values=((chunk, walked_width), values))
    initials = stream_blocks(**{f"initial{i}": ((call.block, walked_width), initial)
                                for i in range(walk_call.width // call.block)})
    staging = (_write_staging(walk_call, bv), column_sums_scratch(walk_call))
    final_landing, after = final_memory_landing(call, bv)
    landing = {**memory_landing(walk_call, bv),
               **({"corrected": held.landing(chunk, bv)} if stores_corrected else {}), **final_landing,
               **table_landing(call, table is not None and table.held > 0, bv)}
    # A sequence's chunks, the mean over the laid sequences; two products a chunk.
    steps = call.chunks / sequences
    grid = {'blocks': value_width // walked_width, 'sequences': sequences, 'heads': call.heads}
    if walk_call.width != width:
        grid['key_blocks'] = width // walk_call.width
    return launch_kernel(program, call, out_type=out_type, grid=tuple(grid.values()),
                         grid_names=tuple(grid), blocks=blocks, stages=tiles.stages,
                         ringed=True,
                         live=sequence_live(walks),
                         steps=steps, model=(2 if call.unit_write and not stores_corrected else 4) * chunk
                         * walk_call.width * walked_width * steps,
                         consumers=tiles.walkers, staging=staging,
                         held=table_held(_states_held(walk_call, values, keys, bv), call, table, bv),
                         once=initials, landing=landing, after=after,
                         # Its last write's column sums an fp32 call's alone (`column_sums`).
                         reduces=held.parts > 1)
