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
  `states._write_terms`, `carried`; `states`, its launch's own module);
- output: each chunk's output from the memory it entered and its own pairs (`algebra.chunk_output`,
  `key_decayed_output`).

Every launch takes whole 64-token chunks: a packed or ragged call's tokens are laid out a chunk at a time
first, a chunk's rows past its tokens zero and its prefix past them held at its last token (fla's masked
loads), so a program's loads and stores are whole tiles; an aligned call's chunks are its rows as they are.
A decay a head's prefix is compensated, a `(hi, lo)` pair in base 2 within each chunk (`algebra.prefix`),
a rounded call's one fp32 sum (`Call.prefix_limbs`), as fla's and mamba_ssm's chunked cumulative sums; a key
dimension's is that pair's high half alone, rounded once (`intra._prefix`), as fla_kda reads one fp32
cumulative sum. A rounded call's decays are each one fp32 exponent (`Call.plain_decays`), as those kernels
raise them; the accurate forms' each an exact exponent (`algebra.between`, `range_decay`, `raised`).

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
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental import pallas as pl

from dew._rime import facts as cost
from dew._rime.facts import Stated, stored
from dew.nn.kernels import generation, recurrence_algebra as algebra, tables, targets, tuning
from dew.nn.kernels.templates import axes, bundles, mosaic, product, resources, ring_family, rings, swizzling
from dew.nn.kernels.templates.operands import Issuer, Parts
from dew.nn.kernels.templates.persistent import CLAIMING_REGISTERS, Scheduled
from dew.nn.kernels.templates.recurrence.table import Table
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid, stated_outputs
from dew.nn.kernels.templates.resources import largest_live_set


def bundle_dtype(dtype) -> jnp.dtype:
    """The 16-bit operands a call of `dtype`'s products take on a bundle (`bundles.of`'s dtype): its own, an
    fp32 call's bf16 parts."""
    return jnp.dtype(jnp.bfloat16 if jnp.dtype(dtype) == jnp.float32 else dtype)


def multiplies(family: mosaic.Family, dtype) -> bool:
    """Whether `family`'s products multiply a call of `dtype`'s operands (`bundle_dtype`'s): every 16-bit
    dtype's, or where its issuer takes fewer (`Family.operand_dtypes`: a v5e's MXU bf16 alone) those."""
    return family.operand_dtypes is None or bundle_dtype(dtype) in family.operand_dtypes


def family_of(dtype=jnp.bfloat16) -> mosaic.Family | None:
    """The bundle of the device's instruction family for a call of `dtype` (`bundles.of`), None where the
    mainloop has none (a CPU's)."""
    return bundles.of(generation.device_generation(), bundle_dtype(dtype), scoped=True)


def issued(dtype=jnp.bfloat16) -> tuple[mosaic.Family, bool]:
    """The bundle a call of `dtype`'s launches issue by, and whether an interpreter runs them: the device's
    (`bundles.of`, a TPU core's where `tpu_offered`), natively where its platform is the one the call is
    chosen for (`generation.backend`); else, off that platform or within an interpreted assumption, the
    assumed device's bundle where it has one, else the interpreted target's (`generation.interpreted_target`),
    so a CPU's check of an A100's route runs mma.sync's bundle at the A100's facts (row 5194), and of a TPU
    core's its MXU bundle (`mosaic_tpu.MXU`) under Pallas TPU's interpreter."""
    tpu = tpu_offered()
    of = functools.partial(bundles.of, dtype=bundle_dtype(dtype), scoped=True, tpu=tpu)
    family = of(generation.device_generation())
    if family is not None and generation.backend() == ('tpu' if tpu else 'gpu'):
        return family, False
    assumed = generation.assumption()
    interpreted = None if assumed is None else of(assumed.generation)
    interpreted = interpreted or of(generation.interpreted_target().generation)
    assert interpreted is not None, "the interpreted target's generation has a bundle for every dtype"
    return interpreted, True


def tpu_offered() -> bool:
    """Whether a TPU core's bundle (`mosaic_tpu.MXU`, `bundles.of`'s `tpu`) serves the mainloop: on a TPU,
    its own or one `assumed` (a compile-only TPU's lowering, or an interpreted check of its route on Pallas
    TPU's interpreter), as `issued` runs it and `template.bundle` plans it: a TPU's automatic route
    launches by it natively where it takes the call (`recurrence_chunk._template_device`)."""
    return targets.tpu(generation.gpu_target())


def value_unit(family: mosaic.Family) -> int:
    """The values' padded width's step on `family`'s bundle: a staged operand's narrowest block of 16-bit
    columns (`Family.narrowest_columns`), which a value tile (`Call.value_block`) and a walk's value block
    divide."""
    return family.narrowest_columns(jnp.bfloat16)


def values_unit(family: mosaic.Family, value_width: int, *, kept: bool, per_key: bool) -> int:
    """The step a call's `value_width` values are padded in on `family`'s bundle: whole value tiles
    (`value_unit`), which the fast backward's launches step through (`Call.value_block`), but whole tiles
    (`block_of`) where its fast backward reads what the forward keeps (`kept`) and either the decay is a key
    dimension's or the family's products read their operands from registers and the values fit one tile: a
    decay a key dimension's key memory backward walks key blocks down to 8 rows, whose memories' cp.async
    copies tile only at whole 128-byte rows ('Number of tiles is not a multiple of 4' at a 16-wide value
    tile), and mma.sync's query-key backward spills at a 16-wide value tile within one tile. Past one tile,
    whole value tiles keep the padding's work off."""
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
    call's products take too; on a family whose bodies address no thread of their own (a TPU core's, whose
    products take any depth its scoped VMEM holds, `MxuIssuer.depths`), its narrowest, the MXU's side."""
    depths = family.depths(jnp.bfloat16)
    return depths[0] if family.addresses_threads else depths[-1]


@dataclasses.dataclass(frozen=True)
class Keys(resources.ByLaunch):
    """The block a config's narrowable launches (`Launch.block`) walk where a compile found one spilling with
    its producers' and residents' ladders run out (`template.Mosaic._narrowed`), every other launch its
    derivation's own: a launch whose need sits at a thread's registers on a family whose products read
    registers spills at some calls and holds at others with the same code (rows 13064, 14261, 14264), and half
    its block halves its tiles or operand fragments."""

    def halved(self, blocks: Mapping[str, int], narrowest: int) -> "Keys | None":
        """These with each of `blocks`' launches whose halved block still meets `narrowest` at half the
        block it walks now; None where none can narrow further."""
        narrowed = {name: block // 2 for name, block in blocks.items() if block // 2 >= narrowest}
        return self.held(narrowed) if narrowed else None


WALKS = ("recurrence_states", "recurrence_reverse")
"""The kernels that walk a sequence's chunks one after another (`Launch.walks_roles`): the states walk and
the reverse walk, a forward alone's by its own name (`named`)."""


def walking(kernel: str) -> bool:
    """Whether `kernel` (`named`'s) is one of the walks (`WALKS`)."""
    return kernel.replace(_ALONE, "recurrence", 1) in WALKS


@dataclasses.dataclass(frozen=True)
class Issuers:
    """The bundle each of a config's launches issues by (`bundles.named`), by kernel, where its derivation
    priced another issuer's below its own (`template.Mosaic._issued`); else the walks' (`WALKS`) `walks`',
    the issuer the derivation staged their rings and roles on (`template.Mosaic.derived`'s candidates), and
    every other launch's `every`'s; the call's own bundle's where None."""

    chosen: tuple[tuple[str, str], ...] = ()
    every: str | None = None
    walks: str | None = None

    def of(self, launch: str) -> str | None:
        return dict(self.chosen).get(launch, self.walks if walking(launch) else self.every)

    def only(self, launches: Collection[str]) -> "Issuers":
        """What launches building `launches` read of it (`Tiles.at`): their own choices, the walks' issuer
        where one of them walks and the others' where one does not, so a candidate whose walks alone differ
        keeps every other launch's lowering, and a trial of the others' issuer every walk's
        (`template.Mosaic.derived`, `_issued`)."""
        walks = [walking(launch) for launch in launches]
        return Issuers(tuple(pair for pair in self.chosen if pair[0] in launches),
                       self.every if not all(walks) else None, self.walks if any(walks) else None)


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
    rate_boundary: Literal['both', 'keys'] = dataclasses.field(default='both', kw_only=True)
    """Which of a limbed call's boundary values pass in `LIMBS` limbs (`Call.limbed`): its memories, their
    gradients and its write's gated keys ('both'), or its gated keys alone ('keys', a bf16 SSD training
    call's default, `template._rate_schedule`), the memories and their gradients one limb as mamba_ssm's
    rounded `prev_states`."""
    grouped_read: bool = dataclasses.field(default=False, kw_only=True)
    local_scores: bool = dataclasses.field(default=False, kw_only=True)
    grouped_terms: bool = dataclasses.field(default=False, kw_only=True)
    """Whether its three-part products' terms of one order share an accumulator (`Family.apart`'s
    `grouped`, `Call.grouped_terms`): the rung a compile's spill steps an accurate call to before its
    ladders' (`template.Mosaic._stepped`)."""
    issuers: Issuers = dataclasses.field(default_factory=Issuers, kw_only=True)
    """The bundle its launches issue by where their derivation priced another issuer's below their own."""
    keys: Keys = dataclasses.field(default_factory=Keys, kw_only=True)
    """The key block its launches of their own key block walk where a compile found them spilling with
    their producers' and residents' ladders run out (`template.Mosaic._narrowed`), every other one the
    call's."""
    split_keys: bool = dataclasses.field(default=False, kw_only=True)
    """Whether the states walk takes a key block a program of a write gated on its keys (`Call.gated_keys`,
    `states._split_keys`): derived at the walk's value block and walkers where the split runs in one wave or
    on a family without a producer (`template.Mosaic._split`)."""
    kept_states: bool = dataclasses.field(default=False, kw_only=True)
    """Whether the states walk keeps the memory in its issuer's own memory across a sequence's chunks
    (`states._kept`: tcgen05's tensor memory, `Issuer.keeps_sums`), each step's decay rescaling it there
    (`corrections.rescaled`) and its write's products accumulating onto it, none of it carried in the
    consumer's registers: pinned where a device times it against the memory carried, no derivation
    offering it yet."""
    claims: bool = dataclasses.field(default=False, kw_only=True)
    """Whether its persistent launches claim their tiles as they run (`Call.claimed`), pinned where a device
    times it against their fixed order: no cost model prices a claim's balance."""

    @property
    def output_block(self) -> int:
        return self.block_v if self.block_o is None else self.block_o

    def product(self, training: bool) -> "Tiles":
        """Only the tiles this product runs. Its other product cannot change its launch or price."""
        if self.forward is None:
            return self
        return dataclasses.replace(self, forward=None) if training else self.forward

    def at(self, kernels: Collection[str]) -> "Tiles":
        """A launch sees only its product and its own limits, so a change to another launch leaves
        its lowering intact (`template.Mosaic.emitted`, `tuning.lowered_once`)."""
        tiles = self.product(training=not all(map(ran_alone, kernels)))
        return dataclasses.replace(tiles, producers=tiles.producers.only(kernels),
                                   residents=tiles.residents.only(kernels), keys=tiles.keys.only(kernels),
                                   issuers=tiles.issuers.only(kernels))


def per_key_refusal(dtype, *, rounded: bool) -> str | None:
    """Why the mainloop refuses a call of `dtype` under a decay a key dimension, None where it takes it: its
    intra launch factors each pair of sub-chunks' decay (`algebra.key_block_pairs`), each sub-chunk's own
    pairs each their own decay (`algebra.key_diagonal_pairs`), and rounds each side's gate once, where the
    fp32 recurrence rounds each pair's. That bars an fp32 call at its exact products (the accurate forms,
    the portable math's at IEEE: fp32 where accurate), not one under the run's fast forms (`rounded`,
    `recurrence_chunk.chunk_rounding`), whose bar is fla's TF32, far coarser. Every bundle takes the rest:
    a TPU core's its launches' whole-tile forms (`Call.whole_tiles`)."""
    if jnp.dtype(dtype) == jnp.float32 and not rounded:
        return "an fp32 call's decay a key dimension at exact products is the portable math's"
    return None


FAST_PARTS = 2
"""The bf16 parts of an fp32 operand under the run's fast forms where its products take no transposed TF32
operand (`_fast_parts`): 16 of its significand's 24 bits, past TF32's 10, JAX's default precision for an
fp32 product (and fla's), their products the parts' three pairs whose orders sum under two. TF32 itself
takes no transposed operand on a warpgroup MMA ('Only f16 WGMMA supports transposes')."""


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
    `rows` apart, each `[rows, columns]`, and `dtype` its value's (fp32 where three parts). `stacked`: its
    parts stream as one, a tile of them stacked and one full and one consumed barrier a stage over a copy a
    part, where its family copies a step's block in pieces (`Transport.copies_in_pieces`, `parted`)."""

    rows: int
    parts: int
    dtype: jnp.dtype
    stacked: bool = False

    @property
    def stored(self) -> jnp.dtype:
        """The dtype its parts are stored in."""
        return jnp.dtype(jnp.bfloat16 if self.parts > 1 else self.dtype)

    def parted(self, name: str) -> rings.Parted:
        """Its parts as streams under `name` (`rings.Parted`): their names, blocks, views, a step's tiles and
        swizzles."""
        return rings.Parted(name, self.parts, self.stacked)

    def views(self, ref, row, rows: int, column, columns: int) -> "PartViews":
        """Its parts' views `[rows, columns]` from `row` and `column`, beside the operand they stream as
        (`PartViews`, its stream named by the launch's `stream_views`)."""
        return PartViews((ref.at[pl.ds(p * self.rows + row, rows), pl.ds(column, columns)]
                          for p in range(self.parts)), self)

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

    def shape(self, columns: int) -> TokenLaid:
        """An output of its layout `[parts * rows, columns]`, its rows the call's tokens' (`TokenLaid`)."""
        return TokenLaid((self.parts * self.rows, columns), 0, self.stored)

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
stability regime."""

LOG2_DECAY_FLOOR = -160.0
"""The least base-2 log decay a token a decay a key dimension's rounded prefix takes where no bound holds its
chunk within `ROUNDED_PREFIX_REACH` (`Call.clamped`): below fp32's least subnormal, 2^-149, so a pair across
a token at it decays to zero, and its gradient through it is zero, as below it. Its chunk's prefix then within
64 x 160, half an ulp there 2^-11, a pair's decay's relative 3.4e-4, inside a 16-bit call's rounding, where
the prefix unclamped (a log decay of -2^26) rounded a later pair's -1 to zero, its decay one where it is
exp(-1) (row 12067)."""


def prefix_limbs(per_key: bool, decay_bound: float | None, chunk: int, dtype, *, rounded: bool = False,
                 slope: bool = False) -> int:
    """The fp32 arrays a decay's prefix within a chunk of `chunk` tokens takes (`intra._prefix`,
    `algebra.prefix`): a decay a key dimension's rounded sum alone, as fla_kda's one fp32 cumsum, where its
    call is `rounded` (the run's fast forms), where its layer bounds its decays a token by `decay_bound` so a
    chunk's prefix stays within `ROUNDED_PREFIX_REACH` (Kimi delta attention's -5 a token: 461), or where its
    call's operands are 16-bit (`dtype`), its decays clamped at `LOG2_DECAY_FLOOR` where no bound holds them
    (`Call.clamped`); else the compensated pair's two (an fp32 call's unbounded decays under the accurate
    forms: its rounding past an fp32 one's). A decay a head's one sum where its call is `rounded`, as fla's
    chunk_local_cumsum and mamba_ssm's _chunk_cumsum sum it (`chunk_forward._scalar_prefix`), but a `slope`'s
    (its exact count's product, `algebra.constant_prefix`); else the compensated pair's two."""
    if not per_key:
        return 1 if rounded and not slope else 2
    if rounded or bounded_prefix(decay_bound, chunk):
        return 1
    return 1 if jnp.dtype(dtype).itemsize == 2 else 2


def clamps(per_key: bool, decay_bound: float | None, chunk: int, dtype, *, rounded: bool = False) -> bool:
    """Whether a call's log decays are clamped at `LOG2_DECAY_FLOOR` before their prefix is summed: a decay a
    key dimension's rounded prefix (`prefix_limbs`, a `rounded` call's among them) that no bound holds within
    `ROUNDED_PREFIX_REACH`."""
    return (per_key and prefix_limbs(per_key, decay_bound, chunk, dtype, rounded=rounded) == 1
            and not bounded_prefix(decay_bound, chunk))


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


def keys_gated(delta: bool, held_parts: int, values_gated: bool, per_key: bool) -> bool:
    """Whether a call's write gate takes the keys' side (`Call.gated_keys`): without the delta rule, its
    values passed between launches in one part (a 16-bit call's under the run's fast forms, `chunk_forward`'s
    `held`), its write not gated on the values (`values_gated`), its decay a head's (a key dimension's writes
    are gated in its weighting launch, `states._write_terms`)."""
    return not delta and not per_key and held_parts == 1 and not values_gated


def paired(gated_keys: bool, per_key: bool, apart: int) -> bool:
    """Whether a call's launches walk its chunk's pairs and its tokens' contractions a block of the role's
    rows at a time (`Call.pair`): a decay a head's whose write gate takes the keys' side (Mamba-2's SSD, a
    lightning call's), every pair a product of its two tokens alone. A key dimension's decay (the intra
    launch's), the delta rule's solve and a readout apart from its group's writes (`Call.apart`) couple the
    chunk's pairs whole."""
    return gated_keys and not per_key and not apart


def limbed(gated_keys: bool, dtype, *, alone: bool) -> bool:
    """Whether a call's chunk boundaries pass values in `LIMBS` bf16 limbs rather than one (`Call.limbed`):
    its write's gated keys (`algebra.keys_gated_carried`), and where its schedule keeps them
    (`Tiles.rate_boundary` 'both') each entered memory and its gradient, for a bf16 keys-gated training call
    (not `alone`). Its chunks cross more boundaries than mamba_ssm's 256 tokens, which no device's chunk
    reaches: at one limb throughout `dA` falls past mamba_ssm's own distance from float64; the gated keys in
    two hold it within that distance, the memories' second limbs far within it at their cost (rows 7877,
    14301). A forward alone is on par at one limb; no fp16 call without the delta rule trains on the
    template (`mainloop_backward.fast_backward_form`)."""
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
    target: targets.GpuTarget
    chunk: int
    """The tokens a chunk (`Tiles.chunk`): every launch's tiles' rows, its square's sides."""
    ranged: bool = False
    """Whether its solve holds the chunk inverse at fp32's range: a 16-bit delta rule whose form proves no
    bound on the inverse's entries (`recurrence.Hooks.inverse_bound`), its merges in bf16 parts
    (`_merged`)."""
    unit_pairs: bool = False
    """Whether every operand of its own pairs is at most one in size: its keys of unit norm
    (`recurrence.Hooks.l2norm`'s, or as `Hooks.write_bound` declares, `Hooks.inverse_bound`'s contract), its
    queries so (`l2norm`, or as `Hooks.unit_queries` declares) and its system's rows (write gates at most
    one, `write_bound`). An own pair's decay may then fold into its key before the row's product
    (`recurrence_algebra.gated`, `key_diagonal_bands`), all it loses below normal in the exact product
    too, as fla's token-parallel diagonal folds it (row 7299); a row of 2^100 against a key of 2^-100
    across a decay of 2^-60 lost its term so. Else the row times the key first; the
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
    fp32's largest, and (255/256) 2^128 on the value."""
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
    issuers: Issuers = dataclasses.field(default_factory=Issuers)
    """Its tiles' (`Tiles.issuers`)."""
    rate_boundary: Literal['both', 'keys'] = 'both'
    """Its tiles' (`Tiles.rate_boundary`)."""
    decayed: bool = True
    """Whether a gradient reaches its decay (`mainloop_backward.kept_backward`'s): a layer whose decay is a
    constant (MiniMax's lightning slopes, `dew.nn.mixers.lightning`) takes none, so its backward forms no
    pair terms (`algebra.scores_gradient`'s `paired`), no memory decay's trace and no decay gradient, as
    fla's lightning backward (`chunk_bwd_dqkwg` under `g_gamma`) forms none."""
    local_scores: bool = False
    head_slope: bool = False
    """Whether its decay is a head's, the same at every token (a slope: MiniMax's lightning)."""
    unit_write: bool = False
    grouped_terms: bool = False
    """Its tiles' (`Tiles.grouped_terms`): what its issuers read (`operands.Issuing`)."""
    claims: bool = False
    """Its tiles' (`Tiles.claims`): whether its persistent launches claim their tiles (`claimed`)."""
    alone: bool = False
    """Whether it is a forward no gradient follows, keeping nothing (`chunk_forward.kept_forward`'s `keeps`):
    its launches named apart (`named`), so a compile's refusal of one is the forward's alone and not a
    training call's at its tiles, whose forward runs launches of the same work (row 10559)."""
    runs: bool = False
    """Whether its walks walk a packed row's runs (`chunk_forward._aligned_runs`), its rows their own chunks:
    a walk stores nothing at a run's chunk the run beside it stores (`Walked.quiet_first`, `quiet_last`)."""
    rounded: bool = False
    """Whether it takes the run's fast forms' numbers (`chunk_forward.forward`'s `rounded`): a decay's prefix
    then one fp32 sum, a head's plain, a key dimension's its compensated sum rounded (`prefix_limbs`)."""
    descending: bool = False
    """Whether its backward's keys' scores' gradient sums its queries from the chunk's last
    (`mainloop_backward.descending_sums`, resolved where its call is routed and carried to its pullback)."""

    def producer(self, launching: Callable) -> int | None:
        """The registers the producer of the launch `launching` makes (`launch_kernel`'s, named for it)
        lowers to (`Tiles.producers`), None at the least."""
        return self.producers.of(named(f"recurrence{launching.__name__}", self))

    def at(self, kernels: Collection[str]) -> "Call":
        """What a launch building `kernels` is given of it: all of it but the other launches' producers and
        residents (`Tiles.at`)."""
        return dataclasses.replace(self, producers=self.producers.only(kernels),
                                   residents=self.residents.only(kernels), keys=self.keys.only(kernels),
                                   issuers=self.issuers.only(kernels))

    def key_block(self, name: str) -> int:
        """The key block the launch `name` walks (`Tiles.keys`), the call's (`block`) where none narrowed
        it."""
        return self.keys.of(name) or self.block

    @property
    def whole_tiles(self) -> bool:
        """Whether its programs take a tile's work whole rather than a thread's share of it: interpreted, or
        on a family whose bodies address no thread of their own (`Issuer.addresses_threads`, a TPU core's),
        where the forms written in per-thread code (`plgpu.inline_mgpu`) take their whole-tile forms and no
        barrier orders its threads' shared-memory reads and writes (`mosaic.synced`)."""
        return self.interpret or not self.family.addresses_threads

    def claimed(self, grid_names: tuple) -> tuple:
        """The grid axes its persistent launches claim their tiles along as they run (`Call.claims`, a B200's
        cluster launch control: `RingFamily.persist`'s `claimed`, a program a tile), none where unpinned.
        A pin it cannot run is refused, never run unclaimed: interpreted (the interpreter claims nothing), on
        a device without the launch control (before sm100), or on a family whose persist claims none (not a
        ring family, or one with no producer warpgroup to claim them, `loads_on_role`: sm120's fed rings)."""
        if not self.claims:
            return ()
        capable = (targets.capability(self.target.generation) or (0, 0)) >= (10, 0)
        if (self.interpret or not capable or not isinstance(self.family, ring_family.RingFamily)
                or not self.family.loads_on_role):
            raise NotImplementedError(
                f"claiming tiles (`Tiles.claims`) take a cluster launch control natively, sm100 and past, on "
                f"a ring family with a producer warpgroup: not {self.family.name} on "
                f"{self.target.generation}{' interpreted' if self.interpret else ''}")
        return grid_names

    @property
    def plain_decays(self) -> bool:
        """Whether its decays take one fp32 exponent each (`algebra.plain_decay`: a pair's, a range's and a
        decay from its chunk's start, forward and backward): under the run's fast forms (`rounded`), as fla's
        and mamba_ssm's chunk kernels raise `exp(g_i - g_j)` of their one fp32 cumulative sum, its exp2
        flushing below fp32's least normal as theirs does; the accurate forms keep exact exponents
        (`algebra.between`, `range_decay`, `raised`), a subnormal decay among them, at several instructions
        an exponent more. An anchored pair's factors (`anchored`'s, either sign) keep their guarded form."""
        return self.rounded

    @property
    def decay_halves(self) -> int:
        """The arrays a key block's prefix takes in the form its pairs' decays read it (`algebra.decay_form`):
        its limbs where its decays are plain (`plain_decays`, `prefix_limbs`), else separated, two."""
        return self.prefix_limbs if self.plain_decays else 2

    @property
    def gated_keys(self) -> bool:
        """Whether the write gate scales keys/scores in fp32 before rounding rather than values (`keys_gated`,
        as mamba_ssm places `dt`; rounding `x dt` added a rounding step). Calls with `values_gated` do not."""
        return keys_gated(self.delta, self.held.parts, self.values_gated, self.per_key)

    @property
    def pair(self) -> int:
        """Rows of a block of a chunk's pairs (`P`): `Family.role_rows` where `paired` holds (SSD, lightning),
        else the whole chunk. Every launch walks a chunk's pairs in blocks of `pair`."""
        return (min(self.chunk, self.family.role_rows) if paired(self.gated_keys, self.per_key, self.apart)
                else self.chunk)

    @property
    def walks_values(self) -> bool:
        """Whether `_reverse` forms `dv` (delta rule's `w^T dv` and per-key decay's `key_reverse_carried`);
        without them `_local_back` computes `dv` per chunk in parallel, off the reverse walk's serial
        path."""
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
    def loops_pairs(self) -> bool:
        """Whether its launches walk a chunk's blocks of pairs (`pair_blocks`) in loops, not unrolled: on a
        family whose products read their operands from registers (mma.sync's, `Family.operands_in_registers`)
        over several blocks, where unrolled ptxas held every block's fragments and addresses at once (a
        128-token chunk's output, scores' backward, local backward and query/key launch spilled on an
        A100)."""
        return self.family.operands_in_registers and self.pair_blocks > 1

    @property
    def limbed(self) -> bool:
        """Whether its chunk boundaries pass values in `LIMBS` bf16 limbs (`limbed`): its write's gated keys
        (`write_keys`), and its memories and their gradients where its schedule keeps them
        (`memories_limbed`), a training call's whose write gate takes the keys' side in bf16."""
        return limbed(self.gated_keys, self.held.dtype, alone=self.alone)

    @property
    def memories_limbed(self) -> bool:
        """Whether its memories and their gradients pass in `LIMBS` limbs (`limbed`, `Tiles.rate_boundary`
        'both'), not its gated keys alone ('keys')."""
        return self.limbed and self.rate_boundary == 'both'

    def _crossing(self, rows: int, limbed: bool) -> Operand:
        """A value its chunks' boundaries pass, `rows` of them: in `LIMBS` bf16 limbs where `limbed`, else as
        `held`."""
        if limbed:
            return Operand(rows, LIMBS, jnp.dtype(jnp.float32), stacked=self.family.copies_in_pieces)
        return dataclasses.replace(self.held, rows=rows)

    @property
    def write_keys(self) -> Operand:
        """The form a keys-gated write takes its gated keys in for its product (`algebra.keys_gated_carried`,
        `states._write_terms`), its rows the call's."""
        return self._crossing(self.rows, self.limbed)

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
        dividing both the tile's width and the values' (`values_unit`'s multiple, `prepared`): padded to the
        tile's width, an 80-wide head would run 128 wide, every launch and XLA's pads and slices around it
        working on the padding."""
        return math.gcd(self.value_width, self.block)

    @property
    def prefix_limbs(self) -> int:
        """The fp32 arrays its decay's prefix within a chunk takes (`prefix_limbs`)."""
        return prefix_limbs(self.per_key, self.decay_bound, self.chunk, self.given.dtype,
                            rounded=self.rounded, slope=self.head_slope)

    @property
    def clamped(self) -> bool:
        """Whether its log decays are clamped at `LOG2_DECAY_FLOOR` before their prefix is summed: a decay a
        key dimension's rounded prefix that no bound holds within `ROUNDED_PREFIX_REACH`."""
        return clamps(self.per_key, self.decay_bound, self.chunk, self.given.dtype, rounded=self.rounded)

    @property
    def memories(self) -> Operand:
        """The memories each chunk enters as its boundaries pass them (`memories_limbed`)."""
        return self._crossing(self.chunks * self.heads * self.width, self.memories_limbed)

    @property
    def gradient_memories(self) -> Operand:
        """The memories' gradients as the boundaries pass them, the memories' form."""
        return self.memories

    @property
    def entered(self) -> Operand:
        """The memories as the output launch reads them (`output.output_launch`), and the fast backward its
        memory decay's sum (`mainloop_backward._memory_sum`): `memories`, their leading limb alone where they
        pass in limbs (`limbed`), as mamba_ssm's output reads its `prev_states` rounded once and as a forward
        alone holds them. Each reads a chunk's memory once: the outputs on par so, the decay's sum a sliver of
        Nemotron-H 4B's rate gradient's error at one limb against the port's (row 7877), where the rate's
        ranges (`algebra.memory_gradients`) read both limbs."""
        return self.memories.leading if self.memories_limbed else self.memories


class PartViews(list):
    """An operand's parts' views (`Operand.views`), a list of them, and the `operand` they are, whose
    layout (`Operand.parted`) `stream_views` streams them by."""

    def __init__(self, views, operand: Operand):
        super().__init__(views)
        self.operand = operand


class Block(tuple):
    """A stream's block `(shape, dtype)` as `Family.streams` takes it, and the copies a step's tile arrives
    in (`rings.Parted.copies`: an operand's stacked parts), which `shared_allocation` passes on."""

    copies: int

    def __new__(cls, shape, dtype, copies: int = 1):
        block = super().__new__(cls, (tuple(shape), dtype))
        block.copies = copies
        return block


def stream_blocks(**blocks) -> dict:
    """Each named stream's parts' blocks (`Operand.parted`): `blocks[name]` its tile's shape and its
    `Operand`; a stacked operand's parts one block of them above one another, a copy a part (`Block`)."""
    found = {}
    for name, (shape, operand) in blocks.items():
        parted = operand.parted(name)
        copies = parted.copies()
        found.update((stream, Block(block, dtype, copies.get(stream, 1)))
                     for stream, (block, dtype) in parted.blocks(shape, operand.stored).items())
    return found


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

    return Parts((view(ref) for ref in operand.parted(name).tiles(slots)), operand.dtype)


def stream_views(index_map=None, /, **parted: PartViews) -> dict:
    """A launch's streams' views by stream part name (`Family.opened`'s `(ref, index_map)`, `rings.viewed`),
    `parted[name]` an operand's parts' views (`Operand.views`): step `i` the `i`-th tile of the stream's rows
    down its view, as wide as the view (the whole view where the stream's tile is), or the tile
    `index_map(i)` names; streamed by the operand's layout under `name` (`Operand.parted`), a stacked
    operand's one stream (`rings.Parted.views`)."""
    index = _down if index_map is None else index_map
    found = {}
    for name, views in parted.items():
        found.update(views.operand.parted(name).views(views, index))
    return found


def column_tile(call: Call, slots, name: str, operand: Operand, j, width: int | None = None):
    """Stream `name`'s slot's `j`-th block of `width` columns, `call.block` where None (`stream_tile`)."""
    width = call.block if width is None else width
    return stream_tile(slots, name, operand, columns=pl.ds(j * width, width))


def block_stored(call: Call, ref, row, column, smem, width: int | None = None):
    """An algebra's emit (`emit(kind, index, grad)`) storing each block's gradient as it comes, in the
    operands' dtype (as fla's prepare_wy_repr_bwd writes them), to `ref`'s `index`-th block of `width`
    columns (`call.block` where None) from `column` on the chunk's rows from `row`, through `smem`
    (`Operand.store`)."""
    width = call.block if width is None else width

    def stored(kind: str, index: int, grad) -> None:
        del kind
        call.held.store(ref, grad, row, call.chunk, column + index * width, width, family=call.family,
                        smem=smem)

    return stored


def prefix_reader(call: Call, refs: dict, head, *, streamed: bool, first):
    """Reader of a chunk's prefix a `Call.pair` block at a time: `read(slots)` returns `(rows, columns)`
    loading block `b` from stream slots (`streamed`) or global memory at `head, first` on demand so vectors
    do not stay live across steps (all read in a prologue, they spill)."""
    family, pair = call.family, call.pair

    def at(slots, name, b):
        return (slots[f"{name}0"].at[pl.ds(b * pair, pair)] if streamed
                else refs[name].at[head, pl.ds(first + b * pair, pair)])

    def read(slots):
        def rows(b):
            return tuple(family.rows_of(at(slots, name, b)) for name in head_names(call))

        def columns(b):
            return tuple(family.columns_of(at(slots, name, b)) for name in head_names(call, column=True))

        return rows, columns

    return read


def triangle(r: int, b: int) -> int:
    """The place of a chunk's block of pairs `(r, b)`, `b <= r`, among its lower triangle's, row by row."""
    return r * (r + 1) // 2 + b


HEAD_VECTORS = ("gate", "low")
"""The streams of a decay a head's prefix as a row's vectors, a limb each (`Call.prefix_limbs`): its high
word, and the compensated pair's low word where its call keeps one."""

COLUMN_VECTORS = ("column_gate", "column_low")
"""`HEAD_VECTORS` as a column's vectors."""


def head_names(call: Call, *, column: bool = False) -> tuple[str, ...]:
    """The names of a decay a head's prefix's vectors (`HEAD_VECTORS`, a column's `COLUMN_VECTORS`), a limb
    each (`Call.prefix_limbs`)."""
    return (COLUMN_VECTORS if column else HEAD_VECTORS)[:call.prefix_limbs]


def vector_views(chunk, head, **refs) -> dict:
    """The streams of a chunk's vectors (`refs[name]`, a decay a head's `[HV, R]` prefix limbs or write
    gates), each its own stream `{name}0` of the head's row at the chunk (`vector_blocks`), where the
    family's copies move a one-dimensional block (`Family.copies_vectors`), none where they do not."""
    return {f"{name}0": (ref.at[head], lambda i: (chunk,)) for name, ref in refs.items()}


def vector_blocks(call: Call, *names, rows: int | None = None) -> dict:
    """The streamed blocks of `vector_views`' streams, `rows` fp32 each (a chunk's where None), where the
    family copies them."""
    return ({f"{name}0": ((call.chunk if rows is None else rows,), jnp.float32) for name in names}
            if call.family.copies_vectors else {})


def _down(step) -> tuple:
    """A view's block indices at `step`: its `step`-th row tile, from its first column."""
    return step, 0


def halves_tiled(family: mosaic.Family, staging):
    """`staging`'s tiles, each a product may read as its right operand staged where its family's products
    split their columns between two halves of whole tiles (`Family.right_swizzle`): one wider than a tile of
    the swizzle its rows fill whose halves are no whole tiles of it, at the right operand's swizzle, the rest
    as layout inference stages them: a 96-column value block staged at its rows' 64 bytes, 32 bf16 columns a
    tile, lowers on tcgen05 at neither dtype ("The M or N MMA instruction size was chosen to be 48, which is
    not a multiple of the tiling of the non-contracting dimension 32"). It restages by a tile's shape, not by
    the product reading it: a left operand or a tile read into registers that meets the condition takes the
    narrower swizzle too, correct at some of its bandwidth."""
    def tiled(tile: pallas_core.MemoryRef):
        # A GPU's shared tile alone takes a swizzle; a TPU core's VMEM tile its compiler lays out.
        if not isinstance(tile, plgpu_core.GPUMemoryRef) or tile.transforms or len(tile.shape) != 2:
            return tile
        columns = tile.shape[-1]
        widest = swizzling.swizzle_columns(tile.dtype, resources.widest_swizzle(tile.dtype, columns))
        if columns <= widest or columns // 2 % widest == 0:
            return tile
        return swizzling.staged(tile.shape, tile.dtype, family.right_swizzle(tile.dtype, columns))

    return jax.tree.map(tiled, staging, is_leaf=lambda leaf: isinstance(leaf, pallas_core.MemoryRef))


def plain_memory(family: mosaic.Family, shape: tuple, dtype):
    """A scratch block laid plainly (`swizzling.plain`) in the memory `family`'s programs stage tiles in: a
    GPU's shared memory unswizzled, a TPU core's VMEM, which its compiler tiles."""
    return family.staged_memory(shape, dtype, swizzling.UNSWIZZLED)


def summed_memory(family: mosaic.Family, shape: tuple[int, int]):
    """An fp32 tile a walk sums into across its steps in shared memory, which its threads write and read
    whole in the accumulator's layout (`summed_into`): staged at the swizzle its fragments pass the banks
    fewest times at (`Issuer.fragment_swizzle`). Plain, a 64-column tile's fragment rows share their banks,
    four passes an access (B200 recurrence_keys_back: 30% of its shared wavefronts)."""
    return family.staged_memory(shape, jnp.float32, family.fragment_swizzle(shape, jnp.float32))



def summed_into(call: Call, tile, value: jax.Array) -> None:
    """`value` added into the fp32 shared `tile` in the family's accumulator layout, which each thread reads
    and writes its own words of (`Family.tile_of`): no thread reads another's, so none waits on them."""
    call.family.written(tile, call.family.tile_of(tile) + value, optimized=False)


def walked_once(call: Call, streams: dict, shared: tuple[str, ...]) -> tuple[dict, dict]:
    """A walk's `streams` (its views or its blocks, by part name) as those its steps stream and those it
    loads once (`mosaic.Walk.once`, on a family whose walks load them, `Family.walks_once`, a persistent
    tile's at its turn): the `shared` ones every step reads alike (`mainloop_backward._query_key_shared`,
    `wy_backward._KEYED`). Streamed, a step each of a group's value heads loaded them again, the 4B SSD's
    twelve where one serves."""
    once = shared if call.family.walks_once else ()
    held = {name: value for name, value in streams.items() if name.rstrip("0123456789") in once}
    return {name: value for name, value in streams.items() if name not in held}, held


def staging_tiles(family: mosaic.Family, operand: Operand, *shapes) -> tuple:
    """A product site's staging tiles, a part of `operand`'s form each, for each of `shapes`, in the memory
    `family`'s programs stage tiles in (`Transport.staged_memory`)."""
    return tuple(tuple(family.staged_memory(shape, operand.stored) for _ in range(operand.parts))
                 for shape in shapes)


def _merges(call: Call) -> tuple:
    """The inverse's staging tiles (`algebra.doubled`'s 'merge' products, both operands fp32 registers): three
    sets, the system's kept across the levels and each level's inverse across its two products, each set a
    `[C, C]` tile an operand's part: an fp32 call's three bf16 parts, a 16-bit call's one fp16, 11 significant
    bits as the TF32 fla merges its blocks in, the inverse rounded to the call's 8 after, well within the bf16
    rounding both arms share. fp16's range holds the inverse and each merge's product of it where the call's
    form proves its entries at most two (`recurrence.Hooks.inverse_bound`: unit keys, write gates at most
    two); unnormalized keys with `beta |k|^2` past two grow it geometrically past fp16's largest (row 2381),
    so such a `ranged` call's merges take fp32's range in two bf16 parts (`_merged`): three spill the solve,
    one loses a normalized call's inverse precision, two keep 16 bits, past the TF32 fla merges in."""
    return staging_tiles(call.family, _merged(call), *[(call.chunk, call.chunk)] * 3)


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
        return Operand(call.rows, parts, jnp.dtype(jnp.float32), stacked=call.family.copies_in_pieces)
    return Operand(call.rows, 1, jnp.dtype(jnp.float16))


def solve_persistent(call: Call) -> bool:
    """Whether the doubling solve (`_solved`) runs persistent: false on `mma.sync` with
    fp32-range merges, where the persistent loop's divmod registers push TF32 solves over 255 (row 9637)."""
    return not (call.family.operands_in_registers and _merged(call).dtype == jnp.float32)


def summing_staging(call: Call) -> tuple:
    """`algebra.summed_pairs`' staging: the fp32 operand's three bf16 parts its 'summed' product takes,
    staged, none where the family's products read their left operands from registers
    (`Family.operands_in_registers`, `summed_issuer`: `Issuer`'s register operand), the triangle's one part
    (`product.Exact`), and the scratch its columns' sums across warps take (`column_sums`): staged there, the
    parts overflow an A100's block at keys 256 wide. A block of the chunk's pairs at a time (`Call.pair`)."""
    chunk = call.pair
    exact_parts = product.bf16_part_count(jnp.float32, accurate=True)
    staged = (() if call.family.operands_in_registers
              else staging_tiles(call.family, Operand(chunk, exact_parts, jnp.dtype(jnp.float32)),
                                 (chunk, chunk)))
    return (*staged, (call.family.staged_memory((chunk, chunk), jnp.bfloat16),), column_sums_scratch(call))


def column_sums_scratch(call: Call) -> tuple:
    """The shared memory the family's column sums take (`Family.column_scratch` fp32 entries), none where
    its reductions take Mosaic GPU's implicit scratch."""
    entries = call.family.column_scratch
    return (call.family.staged_memory((entries,), jnp.float32),) if entries else ()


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


def chunk_liveness(index: int):
    """A chunk's program's liveness (`launch_kernel`'s `live`): its chunk, the `index`-th input's entry
    (`taken`, read as its family reads a table's entry, `entry`), holds tokens."""
    return lambda at, refs, entry: entry(refs[index], at["chunks"]) > 0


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
    walks_roles: bool = False
    """Whether its program runs its own roles (`sequence_walk`: the states and reverse walks), its producer
    lowered where it walks to its call's cap for it (`Call.producer`)."""
    scope: resources.Scope = dataclasses.field(kw_only=True, compare=False)
    """Its allocations at its depth (`shared_allocation`'s scope, whose bytes `shared` counts): its walked
    and once streams as staged, each at its swizzle."""

    def deepened(self, stages: int, target: targets.GpuTarget) -> "Launch":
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
        plan, laid = (found[0] if found else None), ring.scope(stages)
        shared = plan.shared if plan else resources.shared_bytes(family, laid)
        return dataclasses.replace(self, shared=shared, stages=stages, resident=plan.programs if plan else 0,
                                   ring=ring, scope=laid)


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
    (`template._owner`, the longest name it starts with)."""
    if call is None:
        return name
    return name.replace("recurrence", _ALONE, 1) if call.alone else name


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
                      sums: tuple[int, ...] = (), reducing: int = 0, after_walks: tuple = (),
                      persisted: tuple = ()) -> tuple[Callable[[int], dict], Callable[[int], resources.Scope],
                                                      tuple, dict]:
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
    staging returned. A persistent launch's persist's own (`persisted`, `Family.persist_scratch`: a claiming
    launch's claims) counted beside the staging, which its persist scopes."""
    family = call.family
    staged, landed = _roles_staged(family, staging, landing, consumers)
    staged = (*staged, _landed(landed, family))
    # The products' shared memory and barriers where the family keeps them (`Issuer.product_held`, of the
    # scratch `launch_kernel` scopes beside the staging), as wide as any staged tile, past the walks or not.
    scoped = _products_scoped(call, blocks, (*staging, *after_walks), consumers, issues, together, sums)
    products, addresses = family.product_held(scoped), family.product_addresses(scoped)
    # Past the walks, one scope of their own (`after_walk.scoped`), on a family scoping its walks apart a
    # walk's scope beside them (the larger counted), else the program's beside its staging.
    apart = (tuple(jax.tree.leaves(after_walks)),) if family.walks_scoped and after_walks else ()
    beside = () if family.walks_scoped else after_walks

    def copies(streams: dict) -> dict:
        # A stacked operand's stream takes a copy a part (`Block`), each its own on the stage's full barrier.
        return {name: block.copies for name, block in streams.items()
                if isinstance(block, Block) and block.copies > 1}

    def allocations(depth: int) -> dict:
        opened = {"walked": family.streams(blocks, depth, consumers, swizzles=swizzles,
                                           copies=copies(blocks) or None)}
        if once:
            # A stream `swizzles` names staged at its swizzle whether walked or loaded once (the output
            # launch's keys, either way its products' operand layout); the once streams it names none of
            # at their own.
            named = {name: swizzle for name, swizzle in (swizzles or {}).items() if name in once}
            opened["once"] = family.streams(once, 1, consumers, swizzles=named or None,
                                            copies=copies(once) or None)
        return opened

    def scope(depth: int) -> resources.Scope:
        found = allocation_scope(family, allocations(depth), (*staged, *products, *beside, *persisted),
                                 reduces=reduces, after=after, addresses=addresses)
        return dataclasses.replace(found, walks=(*found.walks, *apart), reducing_warpgroups=reducing)

    return allocations, scope, staged, landed


def _products_scoped(call: Call, blocks: dict, staging: tuple, consumers: int, issues: bool,
                     together: tuple[int, ...] = (), sums: tuple[int, ...] = ()) -> tuple | None:
    """The products a launch's family scopes memory for (`Family.scoped`'s `products`): its roles' and each
    width one of its tiles' (its streams', its staging's) or the chunk's, the widths of the sums its walk
    holds across its steps (`sums`, `mosaic.Walk.sums`) and of the groups it sums together (`together`,
    `Issuer.summed_together`'s, each its own accumulator); None where it issues none (a launch of elementwise
    work alone, `own_pairs`')."""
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
    Mosaic GPU reserves the reduction scratch for a kernel with any reduction and none without."""
    program, walks = list(jax.tree.leaves(staged)), []
    for allocated in streams.values():
        held, walked = family.lifetimes(allocated)
        program += jax.tree.leaves(held)
        walks += walked
    return resources.Scope(program=tuple(program), walks=tuple(walks), after=tuple(after), reduces=reduces,
                           addresses=addresses)


def stored_unless(call: Call, quiet: Callable[[], jax.Array], *, only: jax.Array | bool = True
                  ) -> Callable[[Callable[[], None]], None]:
    """A walk step's stores, the function decorated, run where `only` holds (a split key head's first key
    block, `states._split_keys`) unless `quiet()` holds where the call walks a packed row's runs
    (`Call.runs`: a run's chunk the run beside it stores, `Walked.quiet_first`, `quiet_last`); every other
    walk stores each step where `only` holds, `only` True its program as before."""
    def run(stores: Callable[[], None]) -> None:
        if call.runs:
            pl.when(jnp.logical_and(only, jnp.logical_not(quiet())))(stores)
        else:
            pl.when(only)(stores)

    return run


def walk_stores(family: mosaic.Family, stores: int):
    """A walk step's `stores` stores, each through its own landing tile and left in flight (`wait=False`):
    `before()` ahead of each waits until at most `stores - 1` of the thread's stores still read their tiles,
    the oldest of them the same tile's in the step before, so a step's stores overlap the next step's work
    (waited out each, the states walk stalled on them). `sequence_walk` waits them out after its last
    step."""
    return lambda: family.store_wait(stores - 1)



def _landing_keys(landing: dict, family: mosaic.Family) -> dict:
    """Each store's landing tile by name (`_landed`'s keys): its own, or on a family whose stores finish when
    they return (`Family.walks_scoped`) one a shape and dtype, its stores' in turn, so tiles of one form leave
    the walk's ring the room for its depth."""
    shared = family.walks_scoped
    return {name: f"{shape}-{jnp.dtype(dtype).name}" if shared else name
            for name, (shape, dtype) in landing.items()}


def _landed(landing: dict, family: mosaic.Family) -> dict:
    """A launch's stores' shared-memory tiles, `landing[name]` a store's `(shape, dtype)`, by key
    (`_landing_keys`): every family's stores go through shared memory (`Family.stored`, `Family.added`; a TMA
    copy, or rows through registers where a GPU has none), since a product layout's register store of a tile
    to global memory leaves partial 32-byte sectors (JAX's `plan_gmem_transfer` refuses it). Each a landing
    tile (`Family.landing_memory`), whose copy a store leaves in flight (`walk_stores`) its family awaits."""
    keys = _landing_keys(landing, family)
    return {keys[name]: family.landing_memory(shape, dtype) for name, (shape, dtype) in landing.items()}


def _planned_launch(call: Call, launch: resources.Launch) -> resources.LaunchPlan | None:
    """A launch's ring depth and the programs a multiprocessor holds of it (`resources.plan` of `launch`: its
    stated registers and its streams scoped at each depth from its floor to its most), None where it holds at
    none: a config past the device, whose record says so (`Launch.resident` zero) and
    `template.Mosaic.legal` refuses."""
    found = resources.plan([launch], call.family, call.target)
    return found[0] if found else None


def _laid(call: Call, scope: Callable[[int], resources.Scope], registers: int, tiles: int, *,
          stages: int | tuple[int, int] | None, consumers: int = 1, entry: int = 0,
          most_programs: int | None = None, producer: int | None = None
          ) -> tuple[resources.LaunchPlan | None, int, resources.Launch]:
    """A launch's plan, its programs and what its plan read (`resources.Launch`, its streams `scope`d at each
    depth and its stated `registers`): a persistent launch's (`stages` None) as many as a multiprocessor
    holds at once, at most its `tiles`, its rings up to two deep where they run on across its tiles (a
    family's whose walks do not scope their streams apart, `Family.walks_scoped`), at the plan that hides the
    most latency (`resources.hidden`), so a tile's loads go out under the last tile's work: a launch of
    one-step tiles whose program holds a multiprocessor's registers alone, which no other program's warps
    hide; any other a program a tile at its `stages`, or at the depth `resources.plan` takes between a
    `(floor, most)` pair's; None where no multiprocessor holds it (`_planned_launch`), a persistent launch
    then a program a multiprocessor; planned at setmaxnreg's least producer, or at `producer` where its
    producer holds more (a claiming launch's, `CLAIMING_REGISTERS`), its programs launching with
    `entry` registers a thread at least (`resources.Launch.entry`), at most `most_programs` of them a
    multiprocessor (its tiles' `Residents`)."""
    if stages is None:
        most = 1 if call.family.walks_scoped else 2
        launch = resources.Launch(scope, 1, registers, floor=1, most=most, producer=producer, entry=entry,
                                  most_programs=most_programs)
        found = _planned_launch(call, launch)
        held = cost.wave(call.target.multiprocessors, found.programs if found else 1)
        return found, min(tiles, held), launch
    floor, most = stages if isinstance(stages, tuple) else (stages, stages)
    launch = resources.Launch(scope, consumers, registers, floor=floor, most=most, producer=producer,
                              entry=entry, most_programs=most_programs)
    return _planned_launch(call, launch), tiles, launch


def _walk_laid(call: Call, scope: Callable[[int], resources.Scope], registers: int, grid: tuple, *,
               persistent: bool, stages, consumers: int, entry: int, most_programs: int | None,
               producer: int | None = None) -> tuple:
    """`_laid`'s plan of a launch over `grid` and its stated registers: a `persistent` program walking more
    tiles than the launch's programs carries its next tile across the walk (`_persisted`), its index, its
    coordinates a grid axis each and its liveness, a register each, and is planned again with them: unstated,
    a looping walk's syncs and branches spill a program planned without them (row 6495)."""
    tiles = math.prod(grid)
    found, programs, planning = _laid(call, scope, registers, tiles, stages=None if persistent else stages,
                                      consumers=consumers, entry=entry, most_programs=most_programs,
                                      producer=producer)
    if persistent and tiles > programs:
        registers += len(grid) + 2
        found, programs, planning = _laid(call, scope, registers, tiles, stages=None, consumers=consumers,
                                          entry=entry, most_programs=most_programs, producer=producer)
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
    # A stacked operand's block a part's tile its copies' each (`Block`), the tile a product takes.
    shapes = [(block[0][0] // (block.copies if isinstance(block, Block) else 1), *block[0][1:])
              for block in blocks.values()]
    shapes += [leaf.shape for leaf in jax.tree.leaves(staging) if hasattr(leaf, "shape")]
    found = {chunk, algebra.SUB, *(extent for shape in shapes if len(shape) >= 2 for extent in shape[-2:])}
    return tuple(sorted(width for width in found if 16 <= width <= 256 and width % 16 == 0))


Laid = tuple[resources.LaunchPlan | None, int, resources.Launch, int, Callable[[int], dict],
             Callable[[int], resources.Scope], tuple, dict, tuple]
"""A launch laid and planned (`_laid_launch`'s): `(plan, programs, planning, registers, allocations, scope,
staging, landing, after_walks)`."""


def _laid_launch(call: Call, name: str, held: Held, blocks: dict, grid: tuple, stages, *, staging: tuple = (),
                 landing: dict | None = None, once: dict | None = None, consumers: int = 1,
                 swizzles: dict[str, int] | None = None, reduces: bool = True, after: tuple = (),
                 issues: bool = True, together: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                 reducing: bool = False, after_walks: tuple = (), persistent: bool = False,
                 persisted: tuple = (), producer: int | None = None) -> Laid:
    """A launch's tiles laid and planned (`launch_kernel`'s, its arguments' meanings theirs): `(plan,
    programs, planning, registers, allocations, scope, staging, landing, after_walks)`, its consumer
    registers its `held` model's beside its addresses, its shared memory `shared_allocation`'s, planned by
    `_walk_laid` at setmaxnreg's least (a raised producer moves registers within a program's pool, which its
    entry sets and so how many programs a multiprocessor holds; its consumers' share beside it is the
    assembler's to certify, `template.Mosaic._raised`) and at most the residents its tiles cap `name` at."""
    family = call.family
    staging, after_walks = halves_tiled(family, staging), halves_tiled(family, after_walks)
    registers = held.registers(family, addressed((*staging, *after_walks), landing or {}))
    allocations, scope, staged, landed = shared_allocation(call, blocks, staging, landing or {}, once=once,
                                                           consumers=consumers, swizzles=swizzles,
                                                           reduces=reduces, after=after, issues=issues,
                                                           together=together, sums=sums,
                                                           reducing=consumers * reducing,
                                                           after_walks=after_walks, persisted=persisted)
    found, programs, planning, registers = _walk_laid(call, scope, registers, grid, persistent=persistent,
                                                      stages=stages, consumers=consumers,
                                                      entry=held.entry(family),
                                                      most_programs=call.residents.of(name),
                                                      producer=producer)
    return found, programs, planning, registers, allocations, scope, staged, landed, after_walks


def launch_claims(call: Call, name: str, grid_names: tuple, consumers: int) -> tuple:
    """`(claimed, persisted, producer)`: the axes of a persistent launch's `grid_names` it claims tiles
    along (`Call.claimed`), their scratch and its producer's registers, a claimer's CLAIMING_REGISTERS up."""
    claimed, producer = call.claimed(grid_names) if grid_names else (), call.producers.of(name)
    if not claimed:
        return (), (), producer
    persisted = call.family.persist_scratch(consumers, claimed=claimed)[0]
    return claimed, persisted, max(producer or 0, CLAIMING_REGISTERS)


def laid_launch(call: Call, name: str, held: Held, blocks: dict, grid: tuple, stages, **laid) -> Laid:
    """The launch `name` (`recurrence...`, as `named` names it for `call`) laid and planned as `launch_kernel`
    lays it from the same description (`_laid_launch`'s tuple, its plan first: its ring depth and the programs
    a multiprocessor holds, at most its tiles' cap on it, `Call.residents`; None where none holds it), which
    `launch_kernel` takes as given (`laid`) where its caller planned it to choose it."""
    return _laid_launch(call, named(name, call), held, blocks, grid, stages, **laid)


def launch_kernel(program, call: Call, *, out_type, grid, grid_names, blocks: dict, stages: int | tuple, live,
                  steps: float, model: float, held: Held, staging: tuple = (), once: dict | None = None,
                  landing: dict | None = None, persistent: bool = False, reduces: bool = True,
                  after: tuple = (), consumers: int = 1, swizzles: dict[str, int] | None = None,
                  name: str | None = None, issues: bool = True, ringed: bool = False,
                  together: tuple[int, ...] = (), sums: tuple[int, ...] = (), reducing: bool = False,
                  after_walks: tuple = (), read: Mapping[int, jax.ShapeDtypeStruct | TokenLaid] | None = None,
                  block: int | None = None, rows: int | None = None,
                  walks_roles: bool = False, laid: Laid | None = None):
    """`program(at, *refs, streams, staging, landing)` as a kernel over `grid`, `at` a tile's indices by the
    grid's axis names, run where `live(at, refs, entry)` holds (`entry` the family's read of a table's entry,
    `Issuer.entry_of`; a laid call's chunks and sequences are as many as its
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
    the registers its products assemble at least (`Held.entry`, `resources.Launch.entry`), the planner's
    residency read from them. `rows`, where given,
    is the place among its operands of one laid by the call's tokens (its queries, keys, values or the
    output's gradient), whose leading axis states its outputs' rows (`TokenLaid`, `outputs.OUTPUT_DIMS`).

    A `persistent` launch runs `grid`'s tiles on as many programs as the device's multiprocessors hold at
    once, its streams' rings running on across them (`_planned_launch`): the family's `persist` takes each
    tile's walk from its program at the tile's indices (`_tile_at`). A program that `reduces` none takes no
    reduction scratch (`_scope`; the compile gate holds its plan's shared memory to at least the compiled
    kernel's).
    `after` are the `(shape, dtype)` tiles its program scopes after its walks (`final_memory_landing`), which
    its plan counts beside them as its family scopes them. `after_walks` are staging tiles a program of one
    role reads only past its walk, which the launch scopes there (`Family.scoped`'s `after_walks`: their own
    scope after the walks where its family scopes its walks apart, the program's otherwise), the program
    given `after` (`after(fn)` runs `fn(*tiles)`), so a read-out past the walk shares no bytes with the walk's
    tiles (row 13507). A `ringed`
    launch's `stages` are its tiles' ring (`Tiles.stages`), its record its plan's input (`Launch.ring`), which
    a plan at other tiles' depth reads.
    A program of `consumers` consumer roles (a walk's, `Tiles.walkers`) holds each staging and landing tile
    once a role, along a leading axis a role indexes (`role_tiles`): one role's products' tiles are no other's
    to write while its products read them. `together` are the widths of the groups a step sums together
    (`Issuer.summed_together`), each its own accumulator in the products' scratch; `sums` the widths of the
    sums its walk holds across its steps (`mosaic.Walk.sums`), which a family keeping them in memory of its
    own scopes there (`Issuer.keeps_sums`). A `reducing` program's roles reduce across their warps
    implicitly (`own_pairs._anchored_step`'s guard), each its share of scratch (`reducing_warpgroups`).
    `laid`, where given, is this launch already laid and planned by its caller (`laid_launch`'s, at these
    arguments), which it launches as laid."""
    family = call.family
    name = named(name or f"recurrence{program.__qualname__.split('.')[0]}", call)
    assert not after_walks or (consumers == 1 and not persistent), "a walk of one role reads past its walk"
    # Laid once: where the caller planned it to choose it (`laid_launch`, at these arguments), as it did.
    claimed, persisted, producer = launch_claims(call, name, grid_names if persistent else (), consumers)
    laid = laid or _laid_launch(call, name, held, blocks, grid, stages, staging=staging, landing=landing,
                                once=once, consumers=consumers, swizzles=swizzles, reduces=reduces,
                                after=after, issues=issues, together=together, sums=sums, reducing=reducing,
                                after_walks=after_walks, persistent=persistent, persisted=persisted,
                                producer=producer if claimed else None)
    found, programs, planning, registers, allocations, scope, staging, landing, after_walks = laid
    tiles = math.prod(grid)
    threads = 128 * family.warpgroups(consumers)
    # Where no multiprocessor holds the launch, its record says so (`Launch.resident` zero), which the
    # template's legality refuses, and it builds at its shallowest depth, as a probe of the config compiles
    # it.
    shallowest = 1 if persistent else stages[0] if isinstance(stages, tuple) else stages
    stages = found.stages if found else shallowest
    streams = allocations(stages)
    collected = PLANNED.get()
    if collected is not None:
        stepped = sum(math.prod(shape) * jnp.dtype(dtype).itemsize for shape, dtype in blocks.values())
        scoped = scope(stages)
        record = Launch(name, programs, threads, resources.shared_bytes(family, scoped), registers, stages,
                        stepped, found.programs if found else 0, consumers, family, producer,
                        planning if ringed else None, consumers * reducing, block, walks_roles, scope=scoped)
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
        # A claiming launch a program a tile (its scheduler cancels the programs it claims the tiles of).
        laid = ({"grid": (programs,), "grid_names": ("programs",)} if persistent and not claimed
                else {"grid": grid, "grid_names": grid_names})
        # At its plan's residency (`resources.LaunchPlan.programs`), which its registers fit and its roles
        # raise to the share of, its registers and its
        # producer's stated: its schedule moves registers where its model does (`RegisterModel.moves`), the
        # residency its plan took one fact with the registers its program holds.
        return family.kernel(entry, out_type=stated_outputs(out_type, arrays, rows, call), **laid,
                             consumers=consumers, interpret=call.interpret,
                             name=name,
                             cost=Stated(steps * consumers * tiles,
                                         stored(*charged(arrays), *jax.tree.leaves(out_type))),
                             model_flops=int(model * tiles),
                             resident=found.programs if found else 1, registers=registers,
                             producer=producer, reducing_warpgroups=consumers * reducing,
                             # A TPU core scopes its VMEM at the plan's own bytes (`VmemRings.kernel`).
                             shared=found.shared if found and targets.tpu(call.target) else None)(*arrays)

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
                           producer, once=streams.get("once"), claimed=call.claimed(grid_names))
                return
            walked = given({axis: family.program_index(axis) for axis in grid_names})
            if walked is not None:
                # A walk's once streams (`mosaic.Walk.once`) its launch's `once` blocks.
                family.run(streams["walked"], walked, call.interpret, floor=producer,
                           once=streams.get("once"))

        if persistent:
            family.scoped(run, staging, streams=streams, products=products)
        else:
            # An empty program scopes nothing (Mosaic GPU's interpreter takes a scope's allocations in turn).
            at = {axis: family.program_index(axis) for axis in grid_names}
            pl.when(live(at, arrays, family.entry_of))(
                lambda: family.scoped(run, staging, streams=streams, products=products,
                                      after_walks=after_walks))

    return entry


def _recorded(collected: list, record: "Launch", out_type, *arrays):
    """A launch where `template.planned` collects launches (`launch_kernel`'s): its `record` collected, zeros
    of `out_type` its outputs."""
    del arrays
    collected.append(record)
    return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), out_type)


def _persisted(family: mosaic.Family, streams, given, live, arrays, grid: tuple, grid_names: tuple,
               interpret: bool, producer: int | None, *, once=None, claimed: tuple = ()) -> None:
    """A persistent launch's program (`launch_kernel`'s): `grid`'s tiles' walks, each its program's at the
    tile's indices (`given`, `_tile_at`) where `live` holds, on the family's persist, its rings running on
    across them, its once streams (`mosaic.Walk.once`) its launch's `once` blocks a tile's, its producer
    lowered to `producer` (the floor its launch plans with): each tile's whole walk, its segments, prologue
    and read among it (`mosaic.Walk.persisted`). Its tiles in a fixed order over its programs, or claimed
    as it runs along `claimed`'s axes (`Call.claimed`), each its grid index."""
    def tile(at: dict) -> mosaic.Walk:
        """The tile's walk, which a persistent launch's program returns."""
        walked = given(at)
        assert walked is not None, "a persistent launch's program returns its tile's walk"
        return walked

    def schedule(index):
        at = dict(zip(grid_names, index, strict=True)) if claimed else _tile_at(index, grid, grid_names)
        walked = tile(at)
        return Scheduled(live(at, arrays, family.entry_of), walked.steps, walked.views, at, walked.once)

    def issue(_, at, walk, *, active):
        # A tile's steps store what they compute: nothing is left to finish.
        if active:
            tile(at).persisted(walk)

    def finish(*_, **__):
        pass

    persist = family.persist
    if claimed:
        # A ring family's alone (`Call.claimed` refuses the rest).
        assert isinstance(family, ring_family.RingFamily), family.name
        persist = functools.partial(family.persist, claimed=claimed)
    persist(streams, (math.prod(grid),), schedule, issue, finish, consumers=1, axis="programs", outputs=(),
            interpret=interpret, producer=producer, once=once)


def widest_layout(call: Call) -> mosaic.Family:
    """The bundle a launch whose walk waits on its own latency issues by, the solve's (`_solved`) and
    the own pairs' (`own_pairs.intra_own`): of the layouts the call's device takes
    (`bundles.layouts`), the first whose programs a multiprocessor holds most (`Family.programs`, a consumer
    role's), the call's own where none holds more. The solve's persistent programs walk a chunk at a time on
    their products' latency, one a multiprocessor beside a producer leaving its tensor cores idle, so it takes
    warpgroup MMA's layout without a producer (`mosaic_sm90.FED`, two programs a multiprocessor); the own
    pairs issue no products and walk their pairs on their loads' latency, which more resident warps hide
    (row 5260). Interpreted, the interpreted target's (`issued`); a TPU core's, its one bundle."""
    if call.whole_tiles:
        return call.family
    layouts = bundles.layouts(call.target.generation, bundle_dtype(call.given.dtype), scoped=True)
    return max((call.family, *layouts), key=lambda layout: layout.programs(1))


def issuing(call: Call, launching: Callable, default: mosaic.Family | None = None, *, name: str = '') -> Call:
    """`call` on the bundle its tiles took for the kernel `launching` emits (`Tiles.issuers`; its launch's
    `name` where it names one, `weighted_kernel`), else on `default` (the solve's `widest_layout`)."""
    chosen = call.issuers.of(named(name or f"recurrence{launching.__name__}", call))
    family = default if chosen is None else bundles.named(chosen, bundle_dtype(call.given.dtype), call.target)
    return call if family is None or family == call.family else dataclasses.replace(call, family=family)


def _solved_resources(call: Call, *, keeps: bool, applies: bool, narrow: bool) -> tuple:
    """`_solved`'s model FLOPs a tile, held tiles, staging tiles and landings: those of its keys' products
    and the inverse's doubling, and where it `applies` the inverse, of its application to each key and value
    block (`narrow` where a value tile is narrower than a block, `Call.value_block`)."""
    chunk = call.chunk
    width, value_width = call.width, call.value_width
    held = call.held
    # The keys' products and the inverse's doubling (`algebra.doubled`: two whole-tile products of `2 C^3`
    # a level, `log2(C) - 1` levels, masked after they issue), then the inverse against each key and value
    # block.
    model = (2 * chunk * chunk * width + 4 * chunk ** 3 * (int(math.log2(chunk)) - 1)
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
    # bf16 parts, a block a chunk wide), done by then: apart, an fp32 call's tiles overflow the block.
    merging = _merges(call)
    reused = (held.parts > 1 and merging[0][0].dtype == held.stored and call.block == chunk)
    staging = merging if reused or not applies else (
        *merging, staging_tiles(call.family, held, (chunk, chunk))[0],
        staging_tiles(call.family, held, (chunk, call.block))[0])
    if narrow:
        staging = (*staging, staging_tiles(call.family, held, (chunk, call.value_block))[0])
    landing = {"square": held.landing(chunk, chunk)} if keeps else {}
    if applies:
        landing["block"] = held.landing(chunk, call.block)
    if narrow:
        landing["values"] = held.landing(chunk, call.value_block)
    return model, held_tiles, staging, landing


@lowered_once
def _solved(k, v, prefix: tuple, beta, taken, call: Call, *, keeps: bool = True, applies: bool = True,
            reads=None):
    """`(a [R, HV * C], w [R, HV * Dk], u [R, HV * Dv])` as `call.held` of each chunk and value head under a
    decay a head, fla's kkt_solve and recompute_w_u in one program (FlashQLA's first kernel): the keys'
    products (`algebra.keyed`) inverted by doubling on the chunk's tile (`algebra.doubled`, its merges in
    fp16 in a 16-bit call, `_merges`), stored less its unit diagonal (`a`, the backward's), and applied in
    registers to the decayed write-gated keys and the write-gated values (`algebra.weighted`), the inverse
    staged once for every block's product: one launch's tiles and one load of the keys, where two launches
    stored and loaded the inverse between them. Where it `keeps` no inverse (a forward no backward reads,
    `a` None), its store's landing tile goes, room for a second program a multiprocessor. Where it
    `applies` none, `(a,)` alone, which `_weighted` applies (`_solves_apart`). Under an erase along reads of
    their own (`reads` `[R, H * Dk]`, `chunk_forward.forward`'s), the system's rows and the weights are the
    reads' (`b k^T`, `w = X (b beta exp2 g)`), streamed beside the keys."""
    chunk = call.chunk
    reading = reads is not None
    # The system's rows and the weights' operand: the reads where the call takes them, else the keys.
    rows_of = "reads" if reading else "keys"
    call = issuing(call, _solved, widest_layout(call))
    width, value_width, family = call.width, call.value_width, call.family
    # The values a tile narrower than a block (`Call.value_block`): their own staging and landing.
    narrow = applies and call.value_block != call.block
    held = call.held

    def program(at, *refs, streams, staging, landing):
        k_ref, refs = refs[0], refs[1:]
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        v_ref, rest = (refs[0], refs[1:]) if applies else (None, refs)
        limbs = call.prefix_limbs
        prefix_refs, (beta_ref, *rest) = rest[:limbs], rest[limbs:]
        column_refs, (_taken_ref, *outputs) = rest[:limbs], rest[limbs:]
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
        vectors = {**dict(zip(head_names(call), prefix_refs, strict=True)), "write": beta_ref,
                   **dict(zip(head_names(call, column=True), column_refs, strict=True))}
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
            """The vectors as a row's (the prefix's limbs, the write gates) and a column's (the limbs), from
            their streams' slots or from global memory."""
            refs = {name: refs[f"{name}0"] if streamed else ref.at[h, span] for name, ref in vectors.items()}
            return ((tuple(family.rows_of(refs[name]) for name in head_names(call)),
                     family.rows_of(refs["write"])),
                    tuple(family.columns_of(refs[name]) for name in head_names(call, column=True)))

        def step(index, slots, carry, accumulators, loaded=None):
            del index
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            (rowed, betas), columns = found

            def block(name, c):
                return stream_tile(slots, name, call.given, columns=pl.ds(c * call.block, call.block))

            # The key blocks' products into one accumulator: an accumulator a block spills at keys 256 wide.
            product = Issuer(call).summed([("intra", block(rows_of, c), block("keys", c).T)
                                           for c in range(width // call.block)])
            system = algebra.keyed(product, rowed, betas, columns, plain=call.plain_decays)
            merging = Issuer(call, {"merge": list(merges)})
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
            decay = lax.broadcast_in_dim(algebra.raised_decay(rowed, plain=call.plain_decays),
                                         (chunk, call.block), (0,))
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
    inputs = (k, *((reads,) if reading else ()), *((v,) if applies else ()), *prefix, beta, *prefix, taken)
    solved = launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                           grid_names=("chunks", "heads"),
                           blocks=stream_blocks(keys=((chunk, width), call.given),
                                                **({"reads": ((chunk, width), call.given)}
                                                   if reading else {}),
                                                **({"values": ((chunk, value_width),
                                                               call.given)} if applies else {}))
                           | vector_blocks(call, *head_names(call), "write", *head_names(call, column=True)),
                           stages=1, live=chunk_liveness(len(inputs) - 1), steps=1, model=model,
                           held=held_tiles, staging=staging, landing=landing,
                           persistent=solve_persistent(call), reduces=False)(*inputs)
    return solved if keeps else (None, *solved)


def _solves_apart(call: Call) -> bool:
    """Whether a decay a head's solve leaves its inverse's application to `_weighted`: where the doubling's
    merges take multiple fp32 parts (`_merged`, bf16 parts on wgmma) or fp32 TF32 on `mma.sync`
    (`Family.operands_in_registers`): beside the application's tiles the solve spills on wgmma and overflows
    a consumer mma.sync GPU's 99 KB block (row 8569), where one-part TF32 on tcgen05 stays fused."""
    return _merged(call).parts > 1 or not solve_persistent(call)


def whole_blocks(width: int, block: int) -> list[int]:
    """The widths a row of `width` steps through a whole number of `block`s at a time, widest first, each
    dividing it: a row's every block staged whole (192 columns of 64-column blocks take 192 or 64, never
    96, which cuts a 64-column swizzle)."""
    return [each for each in range(width, 0, -block) if width % each == 0 and each % block == 0]


def registers_fit(family: mosaic.Family, registers: int, consumers: int = 1) -> bool:
    """Whether a consumer thread's `registers` (a launch's register model, `Held.registers`) fit a thread's on
    `family` at `consumers` consumer roles (`Family.registers`): any where its bodies address no thread of
    their own (a TPU core's, whose values its compiler places in vregs or VMEM, `Issuer.addresses_threads`),
    which budgets no thread's."""
    return not family.addresses_threads or registers <= family.registers(consumers)


def fitting_block(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple], widest: int,
                  unit: int) -> int:
    """A launch's block of a row it takes a block at a time: the widest whole number of `unit`s dividing
    `widest` (`whole_blocks`) whose register model (`held(block)`, `Held`, beside its addresses into its
    staging and landing tiles there, `staged(block)`) fits a consumer thread's registers
    (`Family.registers`), as the launch states them; `unit` where none does, which the launch then
    refuses."""
    family = call.family
    return next((block for block in whole_blocks(widest, unit)
                 if registers_fit(family, held(block).registers(family, addressed(*staged(block))))), unit)


def key_block(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
              streamed: Callable[[int], dict] | None = None, *, contracted: bool = False,
              reducing: int = 0, after_walks: tuple = ()) -> int:
    """A launch's key block under a decay a key dimension, whose prefix, decays and gated keys it
    holds a block at a time in fp32: from a tile's width (`block_of`) down to the narrowest columns a staged
    operand takes (`key_blocks`: its depth's where the launch's products contract over the key block or it
    issues none, `contracted`), the widest that fits a thread's registers (`fitting_block`); where the launch
    walks its key blocks and
    streams a block at a time (`streamed(block)`, its walked streams there), the block a multiprocessor holds
    most programs of (`_planned_launch`, at its register model and its shared memory), the widest of those:
    its walks wait on their products' latency, which one program a multiprocessor leaves unhidden. A
    launch whose roles reduce across their warps implicitly counts their `reducing` share of scratch
    (`resources.Scope.reducing_warpgroups`), and its staging read past its walk (`after_walks`,
    `launch_kernel`'s) where it has any."""
    if streamed is None:
        # Its blocks each dividing the keys, as `key_blocks`' do.
        return fitting_block(call, held, staged, math.gcd(block_of(call.family), call.width),
                             _key_unit(call, contracted=contracted))
    return resident_key_block(call, held, staged, streamed, contracted=contracted, reducing=reducing,
                              after_walks=after_walks)[0]


def resident_key_block(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
                       streamed: Callable[[int], dict], *, contracted: bool = False, reducing: int = 0,
                       after_walks: tuple = ()) -> tuple[int, int]:
    """`(block, programs)`: the key block of a walk under a decay a key dimension a multiprocessor holds most
    programs of (`_resident`, its roles' `reducing` share of scratch and its staging read past its walk,
    `after_walks`, counted), the widest of those, each block's residency planned once; where none holds a
    program, the narrowest at none, as `fitting_block` falls back: the widest, which the register-unchecked
    gate compiled, spilled where the narrowest's need was the question (row 5298)."""
    def ranked(block: int) -> tuple[int, int, int]:
        programs = _resident(call, held, staged, streamed, block, reducing=reducing, after_walks=after_walks)
        return programs, block if programs else -block, block

    programs, _, block = max(map(ranked, key_blocks(call, contracted=contracted)))
    return block, programs


def _key_unit(call: Call, *, contracted: bool) -> int:
    """The narrowest key block a launch takes: a product's depth where its products contract over the key
    block or it issues none (`Family.narrowest_depth`), else the narrowest columns a staged operand takes
    (`Family.narrowest_columns`: tcgen05's 32, a 64-row product's N split between two lane groups)."""
    family = call.family
    narrowest = family.narrowest_depth(jnp.bfloat16) if contracted else family.narrowest_columns(jnp.bfloat16)
    # Its values laid in the family's layouts, whose column atom a block fills whole (`Issuer.atom_columns`:
    # a sub-chunk's mma.sync rows, `intra.sub_chunked`, tile 32 columns).
    return max(narrowest, family.atom_columns)


def key_blocks(call: Call, *, contracted: bool = False) -> list[int]:
    """The key blocks a walk under a decay a key dimension may take (`key_block`), each dividing the keys,
    widest first, from a tile's width (`block_of`): a TPU core's the MXU's side, which divides its chunks
    (its role's rows times a power of two) and takes a traced row offset into a staged block in one lane
    tile (two of 128 lanes failed Mosaic TPU's layout inference)."""
    widest, unit = block_of(call.family), _key_unit(call, contracted=contracted)
    return [block for block in whole_blocks(widest, unit) if call.width % block == 0]


def launch_fits(call: Call, held: Held, staged: tuple, blocks: dict, *,
                swizzles: dict[str, int] | None = None) -> bool:
    """Whether a launch fits its GPU one stage deep: its consumer thread's registers (`held`, beside its
    addresses into its staging and landing tiles, `staged`) within a thread's (`Family.registers`), and its
    streams' `blocks` one deep (at their `swizzles` where given) beside that staging and landing within a
    block's shared memory (`targets.shared_budget`), its bytes the launch's own (`shared_allocation`, as
    `launch_kernel` lays it)."""
    staging, landing = staged
    _, scope, _, _ = shared_allocation(call, blocks, staging, landing, swizzles=swizzles)
    registers = held.registers(call.family, addressed(staging, landing))
    return (resources.shared_bytes(call.family, scope(1)) <= targets.shared_budget(call.target)
            and registers_fit(call.family, registers))


def _resident(call: Call, held: Callable[[int], Held], staged: Callable[[int], tuple],
              streamed: Callable[[int], dict], block: int, *, reducing: int = 0,
              after_walks: tuple = ()) -> int:
    """The programs a multiprocessor holds of a walk at key block `block` (`_planned_launch`, at its register
    model and its shared memory, its `reducing` warpgroups' scratch and its staging read past its walk,
    `after_walks`, counted), none past a thread's registers or the device's block budget."""
    family = call.family
    staging, landing = staged(block)
    registers = held(block).registers(family, addressed((*staging, *after_walks), landing))
    if not registers_fit(family, registers):
        return 0
    _, scope, _, _ = shared_allocation(call, streamed(block), staging, landing, reducing=reducing,
                                       after_walks=after_walks)
    found = _planned_launch(call, resources.Launch(scope, 1, registers, floor=1, most=1))
    return found.programs if found and found.shared <= targets.shared_budget(call.target) else 0


def _doubling_held(call: Call) -> list:
    """A chunk's inverse by doubling as a thread holds it (`algebra.doubled`): the inverse and a level's merge
    products beside the masks, merges in parts (`_merged`) splitting their operands into them; the system,
    staged negated for the merges, held no longer. The merges stage both operands through the issuer's
    shared buffers (`_merges`) on every family. On tcgen05, whose products accumulate in tensor memory (no
    `Family.takes_register_left` among its families), the masked first result is staged before the second
    merge and read back after it, the inverse beside one result, two tiles there (three overstated ptxas's
    need). On wgmma and mma.sync, which accumulate in registers, a third tile is the need (two understated
    it). Two parts (`FAST_PARTS`, one accumulator in place, `Issuer`) hold one operand's at a time (both at
    once overstated a ranged bf16 call's need); three parts, each product its own accumulator, both (as one,
    an fp32 call's solve spills)."""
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
    """A sequence's row of the template's walks' table `[N, 7]` (`chunk_forward._layout`), its one
    declaration: its first chunk and its chunks, the row whose memory it enters and leaves, whether it
    takes that memory and gives it back (1 or 0; `chunked_launch.Span`'s `takes` and `gives`, its row's
    where it begins and ends its row), and whether the walk stores nothing at its first chunk
    (`quiet_first`) or, walked back, at its last (`quiet_last`): a run of a packed row's aligned chunks
    (`chunk_forward._aligned_runs`) begins at a chunk a document starts in past its first token, whose
    memory and values the run before it stores, and ends a chunk past its last where the next run so
    begins. `C` is its columns' arrays: the host's table, or a kernel's scalar loads of its row
    (`tables.unpacked`)."""

    first: C
    chunks: C
    row: C
    takes: C
    gives: C
    quiet_first: C
    quiet_last: C

    def quiet_at(self, n, *, back: bool = False):
        """Whether its walk stores nothing at chunk `n`: its first, the run before it storing it
        (`quiet_first`); or, walked `back`, its last, the run after it storing it (`quiet_last`)."""
        if back:
            return (n == self.first + self.chunks - 1) & (self.quiet_last > 0)
        return (n == self.first) & (self.quiet_first > 0)


def sequence_live(table: int) -> Callable:
    """A walk's program's liveness (`launch_kernel`'s `live`): its sequence's chunks past zero
    (`Walked.chunks`), its walks' table its launch's `table`-th operand."""
    count = tables.column(Walked, "chunks")
    return lambda at, refs, entry: entry(refs[table].at[at["sequences"]], count) > 0


def fp32_operand(call: Call) -> Operand:
    """The form of the launches' fp32 gradients between them: one fp32 part, a row a token."""
    return Operand(call.rows, 1, jnp.dtype(jnp.float32))


def finished_form(call: Call, once: bool) -> Operand:
    """The form a launch stores a gradient it finishes in: the operands' given form where it stores it
    `once`, nothing added to it after, and they are given whole, as the backward returns it; else fp32
    (`fp32_operand`), which a later sum or the parts take. The one rule of the backward's finished stores:
    the queries' and keys' sums (`mainloop_backward._query_key`, Kimi delta attention's
    `own_pairs.key_pairs_own`), the gated values' (`mainloop_backward._local_values`) and Kimi delta
    attention's values' (`key_backward._key_values_back`): stored fp32, each took an XLA rounding pass after
    (rows 5668, 5260, 11955)."""
    return call.given if once and call.given.parts == 1 else fp32_operand(call)


def _weighted_held(call: Call, block: int) -> Held:
    """`_weighted`'s consumer thread at key block `block`: under the delta rule the inverse beside a value
    block's product; its decay and its keys or values; under a decay a key dimension the key block's prefix,
    its range decay's two terms (`algebra.range_decay`, as `between`'s) and its decayed write too.
    The decayed keys alone (`recurrence_decayed_keys`, no delta rule) hold no inverse, which no step reads."""
    chunk = call.chunk
    held = call.held
    # Under a decay a key dimension with the delta rule, a value block's steps before the key blocks': the
    # inverse, a value tile, its write-gated fp32 copy beside the product's accumulator and fragments
    # (unstated, the gated copy took registers past its residency's).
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


def weighted_kernel(call: Call) -> str:
    """`_weighted`'s kernel: without the delta rule the decayed keys alone, a kernel apart from the delta
    rule's in a training call forming both, so the gate reads each module and its spill apart."""
    return "recurrence_weighted" if call.delta else "recurrence_decayed_keys"


@building(lambda launch: ("recurrence_weighted", "recurrence_decayed_keys"))
def _weighted(k, v, a, prefix: tuple, beta, taken, call: Call):
    """`(w [R, HV * Dk], u [R, HV * Dv])` as `call.held` (`algebra.weighted`): the inverse against the decayed
    write-gated keys and against the write-gated values, under the decay's `prefix` (`chunk_forward._Run`'s);
    under a decay a key dimension `(w, u, the keys decayed to their chunk's end [R, HV * Dk])` as `call.held`
    (`algebra.key_decayed_write`, which the memory takes), and the decayed keys alone without the delta rule
    (`a` None). There a step takes a key block and a value block (the longer row's blocks alone past the
    shorter's), the inverse and the write gates loaded once a chunk for both where the family holds once
    streams apart (`mosaic.Walk.once`), as fla_kda's recompute_w_u forms w and u in one program: the values'
    products formed beside the key walk's first step hold one program a multiprocessor, and a launch of
    their own reads the inverse and the write gates again."""
    chunk, width, value_width, family, held = call.chunk, call.width, call.value_width, call.family, call.held
    # Under a decay a key dimension a walk of the key blocks, the block a multiprocessor holds most programs
    # of (`key_block`): streaming every block at once, its shared memory holds one program.
    keyed = (key_block(call, functools.partial(_weighted_held, call),
                       functools.partial(_weighted_staged, call),
                       functools.partial(_weighted_streamed, call)) if call.per_key else call.block)
    # Under a decay a key dimension with the delta rule, the call's value block beside each step's key block,
    # not as many narrow value blocks as key blocks.
    key_steps = width // keyed if call.per_key else 1
    vb, plain = call.value_block, call.plain_decays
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
            # The key block's last token's prefix, read from global memory ahead of the slots' wait.
            ends = pl.ds(h * width + index * keyed, keyed)
            last = (tuple(family.columns_of(ref.at[row + chunk - 1, ends]) for ref in prefix_refs)
                    if key_step else ())
            # Every slot waited for each step, the values' too, which the first step alone reads: a load no
            # step waits for leaves its barrier's phases unobserved (the interpreter refuses it).
            slots.acquire_all()
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            betas, rowed = found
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
            if rowed is not None:
                decay = lax.broadcast_in_dim(algebra.raised_decay(rowed, plain=plain), (chunk, keyed), (0,))
            # Under a decay a key dimension the step's own key block (its streams' slots whole), else each.
            for c, block in (([(index, None)] if keys else []) if call.per_key
                             else [(c, pl.ds(c * keyed, keyed)) for c in range(width // keyed)]):
                tile = stream_tile(slots, "keys", call.given, columns=block).value()
                if call.per_key:
                    limbs = tuple(tile.value() for tile in limb_tiles(call, slots))
                    decay = algebra.raised_decay(limbs, plain=plain)
                    written = algebra.key_decayed_write(tile, limbs, last, plain=plain)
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
    # Its streams split into those its walk steps through and those loaded `once` (`_weighted_once`).
    streamed = _weighted_streamed(call, keyed)
    walked = {name: block for name, block in streamed.items() if name not in once}
    held_once = {name: block for name, block in streamed.items() if name in once}
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"),
                         blocks=walked, once=held_once or None,
                         stages=(1, 2) if call.per_key else 1, live=chunk_liveness(len(inputs) - 1),
                         steps=steps, model=model, held=_weighted_held(call, keyed),
                         staging=staging, landing=landing,
                         name=weighted_kernel(call),
                         # A key block's walk a program a tile: persistent, it overstates its model's FLOPs.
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
    held = call.held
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
               **({} if call.per_key else dict(zip(head_names(call), prefix_refs, strict=True)))}
    streamed = family.copies_vectors
    if streamed:
        views |= vector_views(n, h, **vectors)

    def read(refs):
        """The write gates and a decay a head's prefix, a row's vectors, from their streams' slots or from
        global memory."""
        rows = {name: family.rows_of(refs[f"{name}0"] if streamed else ref.at[h, span])
                for name, ref in vectors.items()}
        return rows.get("write"), None if call.per_key else tuple(rows[name] for name in head_names(call))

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
            for part in operand.parted(name).names}


def _weighted_once(call: Call) -> tuple[str, ...]:
    """`_weighted`'s streams loaded once a chunk (`mosaic.Walk.once`): under a decay a key dimension with the
    delta rule, where the family holds once streams apart (`walks_once`), the inverse and the write gates
    every step reads alike; none else (a decay a head's launch walks one step)."""
    if not (call.per_key and call.delta and call.family.walks_once):
        return ()
    return (*call.held.parted("inverse").names, *vector_blocks(call, "write"))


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
        # The values whole under a decay a head; a value block a step beside the key blocks' under a key
        # dimension's (`Call.value_block`).
        values = call.value_block if call.per_key else call.value_width
        given.update(inverse=((chunk, chunk), call.held), values=((chunk, values), call.given))
    return given


def _weighted_streamed(call: Call, keyed: int) -> dict:
    """`_weighted`'s walked streams at key block `keyed` (`_weighted_blocks`), its vectors' beside."""
    return stream_blocks(**_weighted_blocks(call, keyed)) | vector_blocks(
        call, *(("write",) if call.delta else ()), *(() if call.per_key else head_names(call)))


def _weighted_staged(call: Call, keyed: int) -> tuple:
    """`_weighted`'s staging tiles and landings at key block `keyed`: its products' staged operands where
    the delta rule takes them, a value tile's (`Call.value_block`) and a key block's, one set where they
    are as wide, and their landings: a value tile's, a block's and a key block's own only where it is one."""
    chunk, vb = call.chunk, call.value_block
    held = call.held
    widths = ((chunk, vb), (chunk, keyed if call.per_key else call.block))
    staging = staging_tiles(call.family, held, *dict.fromkeys(widths)) if call.delta else ()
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
                  walkers: int = 1, producer: int | None = None, table: Callable | None = None,
                  keeps: bool = False) -> None:
    """A sequence's memory over `walkers` value blocks `bv` wide, one a consumer role beside one producer
    (`Tiles.walkers`): the memory each role takes, its columns of each key slice's tile `{name}{i}` of
    `memory` (`entering`, the opened streams and their views), zero where the `sequence` (`Walked`) takes
    none; the role's `step(role)` over its chunks of `walked` (the same, its value streams the roles'
    columns side by side); and the memory it gives written to each slice's view `out(role, i)` where it
    gives one, through `landing(role)` (a slice's shared tile, `_landed`, or where None one scoped
    after the walk, `final_memory_landing`) (`states._states`', and `_reverse`'s from its last chunk). Where
    `prefetch(n)` is given, it loads chunk `n`'s own values from global memory (its prefix), a step ahead:
    each step issues the next chunk's loads before its own work and takes the ones the step before issued
    (`step(role)(n, slots, state, accumulators, loaded)`), so their latency is the step's, not on its path.
    Its producer lowers to `producer`, the floor its launch plans with (`launch_kernel`'s; where None
    `resources.producer_floor`). A forked call's walk takes a role's table (`table(role)`: `Taking`, or the
    reverse walk's `Returning`): before each step its memory as the table gives it, after it as the table
    keeps it, and at the walk's start the table opened where it opens. Where the walk `keeps` the memory in
    its issuer's own memory (`Tiles.kept_states`), the memory is the chunks walk's sums (`Family.walk`'s,
    `Issuer.accumulated`'s) from the memory it takes, each step given no memory and its key slices as those
    sums (`step(role)(n, slots, (), sums, loaded)`), which it reads and writes in place, returning none."""
    family, slices = call.family, call.width // call.block
    assert not (keeps and table is not None), "a forked call's table takes its memory up between chunks"
    sums = ((call.block, bv),) * slices if keeps else ()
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
                # the fetched vectors live across the step alone, not the table's reads too, which spills a
                # forked forward (row 5376).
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
        carried: list | tuple = () if keeps else state
        carry = carried if prefetch is None else (carried, prefetch(start))
        carry, finals = family.walk(family.fed(chunks, views, start, start + count, wg),
                                    ((walked_step, start, start + count),), carry, sums, call.interpret,
                                    first=start, initial=tuple(state) if keeps else None)
        if keeps:
            state = list(finals)
        elif prefetch is not None:
            state = carry[0]
        else:
            state = carry
        # The steps' stores left in flight (`walk_stores`) done reading their tiles before the program ends.
        family.store_wait(0)

        @pl.when(written > 0)
        def _():
            def store(smem):
                family.stored(list(state), [out(role, i) for i in range(slices)], smem=smem)

            if landing(role) is None:
                swizzling.run_scoped(store, family.staged_memory((call.block, bv), jnp.float32))
            else:
                store(landing(role))

    def streamed():
        family.stream(entered, entered_views, 0, 1)
        family.stream(chunks, views, start, start + count)

    family.scheduled(walkers, consumer, streamed, floor=producer)


def _roles_staged(family: mosaic.Family, staging: tuple, landing: dict, consumers: int
                  ) -> tuple[tuple, dict]:
    """`launch_kernel`'s staging and landing tiles for `consumers` roles: each once a role along a leading
    axis a role indexes (`role_tiles`) where more than one role shares the program."""
    if consumers == 1:
        return staging, landing
    return (jax.tree.map(lambda tile: family.staged_memory((consumers, *tile.shape), tile.dtype), staging,
                         is_leaf=lambda leaf: isinstance(leaf, pallas_core.MemoryRef)),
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



def final_memory_landing(call: Call, bv: int) -> tuple[dict, tuple]:
    """`sequence_walk`'s final memory's landing, a key slice `[block, bv]` fp32: `(landing, after)`, the
    launch's own tile (`landing['final']`) where its family's walks share its scope, else one the walk
    scopes after it (`after`, `launch_kernel`'s; `Family.walks_scoped`), which takes no more than the walk's
    tiles, leaving the walk's ring its depth."""
    final = ((call.block, bv), jnp.float32)
    return ({}, (final,)) if call.family.walks_scoped else ({"final": final}, ())
