"""A packed read's rows dealt among a step's row shards by their attention work (`WorkBalance`).

Rows packed to one length hold one row's matmul work each, and attention work that grows with the square of
each document's length: a row of one long document holds many times a row of many short ones. Every data
parallel rank runs a step's microbatches together, so a rank whose rows hold the long documents holds the
others at each microbatch's collectives. A device's microbatch `m` of a step run in `split` is every row of
the device's own whose place among them is `m` modulo `split` (`dew.training.distributed.microbatch`), so
where the rows at each place hold like work on every device, every microbatch does, whatever the split.
Over a window of `steps` steps' rows, ranked by their work (`row_work`), each step takes one contiguous
block of like-ranked rows, cut into strata of one row a row shard (`DataPartition.row_multiple` of each
share), the lightest at each device's first place, each stratum's rows dealt among the shards by the
window's draw. A window is read whole
before its first row is given, the next read a row for each row given, and its position saved, as a window
shuffle's (`dew.data.ordering.Windowed`): where its parent stood at its start, the window's count and the
rows given of it, so a resume reads the window again and gives on from where it stood."""

from __future__ import annotations

import bisect
import dataclasses
import functools
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew.batch import (
    COORDINATES_FIELD,
    EXAMPLES_CONSUMED,
    POSITIONS_FIELD,
    SEGMENTS_FIELD,
    VALID_ROWS,
    VALIDITY_FIELD,
    Batch,
)
from dew.data.analysis import _written
from dew.data.completion import ROWS, Completed, Numbered, evenly, released_in_place
from dew.data.dataset import DataPartition, IndexedRows
from dew.data.facts import (
    combined_facts,
    declared_opaquely,
    facts_past,
    facts_through,
    fields_held,
    fields_past,
    seeded,
)
from dew.data.ordering import Placed, Windowed, WindowOrder
from dew.data.pipeline import (
    CONSUMED,
    LAID_DOCUMENTS,
    TOKEN_FIELDS,
    BatchStage,
    Combined,
    Pack,
    PackedLayout,
    Pipeline,
    Shuffle,
    Stage as Written,
    WorkBalance,
    chains,
    children,
    lays_out_windows,
    runs,
)
from dew.data.plan import EARLIER, earlier
from dew.data.sources.base import Source, beneath, materialized, stated
from dew.data.sources.memory import Memory
from dew.data.staging import Stage
from dew.data.steps.generic import Fields
from dew.layout import token_fields, token_layout

if TYPE_CHECKING:
    from dew.data.lowering import _Build


type Layout = tuple[tuple[str, str], ...]
"""A token field's own layout columns the rows hold, each (`WORK` part, column)."""


@dataclasses.dataclass(frozen=True)
class RowWork:
    """What a balanced batch reads its rows' work of (`row_work`): `field`'s token layout, or, `laid`, the
    documents a step before the batch laid its windows out in (`LaysOutWindows`, `LAID_DOCUMENTS`: a
    grouped decision window's rows), which a read's plan states (`WorkBalance.LAID`). The layout is the
    columns of it the field's own `layout` names (`arriving_work`: none where none reaches the batch, the
    field read by its size), else those the rows hold under its name (`dew.layout.token_fields`), as a
    field a balance names and every reading before `WorkBalance.CARRIED`'s are read (None)."""

    field: str
    laid: bool = False
    layout: Layout | None = None


_BY_LAYOUT = frozenset({WorkBalance.CARRIED, WorkBalance.LAYOUTS})
"""The readings of a balance's carried field that read the columns of its own layout that reach the batch
(`RowWork.layout`), and carry the fields its join's chains own (`_Arrived.owned`)."""


def row_work_of(balance: WorkBalance, pipeline: Pipeline, unnamed: frozenset[str] = frozenset()) -> RowWork:
    """What a balanced batch reads its rows' work of (`RowWork`): the field it names (`WorkBalance.field`),
    else what its rows arrive at the batch holding it in (`arriving_work`). Read on from a position that names
    no such rule (`unnamed`, `dew.data.plan.SINCE`), what the Dew that saved it read: of windows a step laid
    out itself, their first token field (`earlier_work`); of others, the field by the name a pack gave it
    where the rows still hold one so named, else what they arrive holding as the Dew that first carried names
    carried them (`unmarked_field`). Read on from one naming an earlier reading of the carried names
    (`WorkBalance.ARRIVING`, `WorkBalance.PROJECTED`: `dew.data.plan.EARLIER`), what they arrive holding as
    that reading carried them."""
    if balance.field is not None:
        return RowWork(balance.field)
    if _arriving(pipeline).laid:
        return earlier_work(pipeline) if "balance_work" in unnamed else RowWork(LAID_DOCUMENTS, laid=True)
    for reading in EARLIER["balance_fields"]:
        if earlier("balance_fields", reading) in unnamed:
            return arriving_work(pipeline, reading=reading)
    if "balance_fields" in unnamed and (unmarked := unmarked_field(pipeline)) is not None:
        return RowWork(unmarked)
    return arriving_work(pipeline)


def earlier_work(pipeline: Pipeline) -> RowWork:
    """What a Dew before `WorkBalance.LAID` read the work of windows a step laid out itself of: the first
    token field of the last pack before the batch, else of the packed source's, else the default, its chain's
    own alone. A window naming its documents only as its step laid them out is one document of it."""
    packs = [stage for stage in _written(pipeline.source, pipeline.stages[:pipeline.batch_at])
             if isinstance(stage, Pack)]
    if packs:
        return RowWork(packs[-1].fields[0])
    if isinstance(pipeline.source, PackedLayout):
        return RowWork(pipeline.source.packed_layout()[0].fields[0])
    return RowWork(TOKEN_FIELDS[0])


def unmarked_field(pipeline: Pipeline) -> str | None:
    """The field a read restored to a position naming no `balance_fields` rule reads its rows' work along, as
    the Dew that saved it read it: a pack's first token field by the name it was packed under, of a join the
    one its chains held in common so, where the batch still holds it or a work column of it under that name
    (`WORK`), as every Dew before `WorkBalance.CARRIED` read it; else the first the rows arrive holding as the
    Dew that first recorded that rule carried them (`WorkBalance.ARRIVING`), which named none where no
    earlier field survived. None where neither reads one, or the rows hold laid windows."""
    named = _arriving(pipeline, carry=False)
    # Carried as that Dew carried them, in the columns its packs made (`Pack.columns`), as every Dew before
    # the rule read them; the inventory `WorkBalance.ARRIVING` took a pack to make is a marked position's
    # alone (row 21470: an unmarked read of a pack's later field, its first and the field removed, read that
    # field's segment ids, which no window held).
    landed = _arriving(pipeline, reading=WorkBalance.ARRIVING, made=False)
    if named.laid or landed.laid:
        return None
    if named.fields and {named.fields[0], *(f"{named.fields[0]}_{part}" for part in WORK)} & landed.held:
        return named.fields[0]
    return landed.fields[0] if landed.fields else None


def arriving_work(pipeline: Pipeline, *, reading: str = WorkBalance.CARRIED) -> RowWork:
    """What the rows arriving at `pipeline`'s batch hold their work in (`RowWork`): the documents of windows
    a step before it lays out itself (`LaysOutWindows`), else the first token field they arrive holding
    (`_arriving`, as an earlier `reading` carried it), the default's where every chain of a combination holds
    it, read by the columns of its own layout that reach the batch, which an earlier reading took by the
    field's name. A combination whose chains arrive holding none in common, or some laid out and some not,
    reads no one work of its rows."""
    arrived = _arriving(pipeline, reading=reading)
    if arrived.laid:
        return RowWork(LAID_DOCUMENTS, laid=True)
    if not arrived.fields:
        held = [_arriving(child, reading=reading) for child in children(pipeline)]
        raise ValueError("a balanced batch reads one work of every row it stacks, and the chains it combines "
                         f"arrive holding none in common: {held}")
    field = arrived.fields[0]
    return RowWork(field, layout=dict(arrived.layouts).get(field) if reading in _BY_LAYOUT else None)


WORK = (COORDINATES_FIELD, SEGMENTS_FIELD, VALIDITY_FIELD)
"""The columns of a token field `row_work` reads its rows' work from, each `<field>_<part>`: its coordinates,
else its segment ids and validity (`dew.layout.token_layout`); positions alone give none, and a field holding
none of them is read by its own column's size."""


class _Arrived(NamedTuple):
    """What the rows reach a balanced batch holding (`_arriving`): documents a step laid out (`laid`); else
    the name each token field's work is read under there (`_carried`), the first a balance reads, the names
    of the columns the batch holds (`held`), and the names of fields' own columns where their work is read
    under another (`owned`), which a join reads only where its chains hold no field's work in common."""

    laid: bool
    fields: tuple[str, ...] = ()
    held: frozenset[str] = frozenset()
    owned: tuple[str, ...] = ()
    layouts: tuple[tuple[str, Layout | None], ...] = ()
    """The columns of its own layout each field, by a name it is read under, holds there; a name none states,
    unknown (None)."""


def _carried(fields: Sequence[str], columns: Sequence[str], stages: Sequence[Written],
             stated: Mapping[str, object], *, reading: str = WorkBalance.CARRIED,
             layouts: Mapping[str, Layout | None] | None = None) -> _Arrived | None:
    """`fields`, token fields rows hold in `columns`, the columns their producer made (`_made`), as the rows
    hold them past `stages`: each column's origin projected through every column step as the step projects a
    record (`Fields.projected`: renamed, selected, removed, a rename onto a held name overwriting it), a step
    declaring what it makes keeping the columns it leaves and adding its own, of no origin: given them as
    `stated`, the facts of the rows before `stages`, state them, each of the shape they state of it, else of
    none (`dew.data.facts.seeded`, `facts_past`), a field it leaves of no fixed shape held. Each field's own
    layout is its `<field>_<part>` columns (`WORK`), or
    the ones `layouts` names (a join's, as its chains agree on them; None where no one states them), and the
    columns of it that reach the rows are the field's layout there (`_Arrived.layouts`). Each field is read
    under the name its work columns arrive under as `<name>_<part>`, else under its own column's name, and a
    field holding neither is left out; a field read under its work's name also offers its own column's
    (`_Arrived.owned`). None where a step among them changes the rows' fields without saying how, which
    leaves what they hold unknown. An earlier `reading`: as the Dew that first recorded
    `WorkBalance.CARRIED` carried them (`WorkBalance.ARRIVING`), each column projected alone, an overwritten
    one's origin kept, and every column unknown past a step that states fields other than it was given; each
    earlier one, as it gave and read a step's fields (`dew.data.facts.fields_past`)."""
    landed, current = reading == WorkBalance.ARRIVING, reading == WorkBalance.CARRIED
    held: list[tuple[str, str | None]] = [(name, name) for name in columns]  # Each column and its origin.
    # A token field its rows' producer made no column of, which a step makes, is that field under the
    # current reading, whatever it was made from (row 21559's review: a tokenizer's ids under `text`, read
    # from `caption`, were of no origin and the read refused). An earlier one read it as none, and so
    # refused it: the only field of an unpacked chain, every pack's and join's a column made.
    made = frozenset(fields) - frozenset(columns) if current else frozenset()
    # The current reading gives each step the fields it carries as the rows' facts state them, those of no
    # stated shape held of none, and holds a field a step leaves of no fixed shape; the earlier ones read
    # them as they gave and read them (row 21559: a tokenizer's ids read as no field; its review: a step
    # given None for each field's shape).
    facts = seeded(stated, columns)
    for stage in stages:
        ran = runs(stage)
        if current:
            if (past := facts_past(stage, facts)) is None:
                return None
            facts = past
        if ran is not None and isinstance(ran.step, Fields):
            step = ran.step
            held = ([(moved, origin) for name, origin in held
                     for moved in step.projected({name: origin}, known=True)]
                    if landed else list(step.projected(dict(held), known=True).items()))
            continue
        names = [name for name, _ in held]
        after = frozenset(fields_held(facts)) if current else fields_past(stage, names)
        if after is None or (landed and after != frozenset(names)):
            return None
        if not landed:
            origins = dict(held)
            held = [(name, origins.get(name, name if name in made else None)) for name in after]
    arrived = {origin: name for name, origin in held if origin is not None}
    names, owned, laid = [], [], {}
    for field in fields:
        given = (tuple((part, f"{field}_{part}") for part in WORK) if layouts is None
                 else layouts.get(field) or ())
        reaches = tuple((part, arrived[origin]) for part, origin in given if origin in arrived)
        work = [name.removesuffix(f"_{part}") for part, name in reaches if name.endswith(f"_{part}")]
        own = arrived.get(field)
        read = work[:1] or ([own] if own is not None else [])
        names.extend(read)
        owned.extend([own] if work and own is not None and not landed else [])
        known = layouts is None or layouts.get(field) is not None
        for name in (*read, *([own] if own is not None else [])):
            laid.setdefault(name, reaches if known else None)
    return _Arrived(laid=False, fields=tuple(dict.fromkeys(names)), held=frozenset(name for name, _ in held),
                    owned=tuple(dict.fromkeys(owned)), layouts=tuple(laid.items()))


def _made(pack: Pack, reading: str) -> tuple[str, ...]:
    """The columns `pack`'s windows hold (`Pack.columns`), or those the Dew that first recorded
    `WorkBalance.CARRIED` took them to hold (`WorkBalance.ARRIVING`): each token field and each `along` field
    with its segment ids and positions, the later token fields' among them, which its windows lay out in the
    first's."""
    if reading != WorkBalance.ARRIVING:
        return pack.columns()
    return tuple(name for field in (*pack.fields, *(name for name, _ in pack.along))
                 for name in (field, f"{field}_{SEGMENTS_FIELD}", f"{field}_{POSITIONS_FIELD}"))


def _agreed(fields: Sequence[str], arrived: Sequence[_Arrived]) -> dict[str, Layout | None]:
    """Each of `fields`' layout, by the name the chains a join combines read it under, as all of them hold
    it: the columns of its own each holds alike (none where they differ, the field read by its size), None
    where one of them states none."""
    layouts = [dict(each.layouts) for each in arrived]
    agreed: dict[str, Layout | None] = {}
    for field in fields:
        known = [layout for each in layouts if (layout := each.get(field)) is not None]
        agreed[field] = (tuple(pair for pair in known[0] if all(pair in each for each in known[1:]))
                         if len(known) == len(layouts) else None)
    return agreed


def _arriving(pipeline: Pipeline, *, carry: bool = True, reading: str = WorkBalance.CARRIED,
              made: bool = True) -> _Arrived:
    """What the rows arriving at `pipeline`'s batch hold (`_Arrived`): documents a step before it laid out
    (`LaysOutWindows`); else their token fields in the columns their producer made, as every column step
    before the batch leaves them (`_carried`; as they were made, where not `carry`): the last pack's, a memory
    read's steps among those it ran as it held its rows (`_written`); else, a chain combining others (a
    mixture's, phases', a concatenation's), the fields every one of theirs arrives holding, the default first
    where all hold it, else, where they hold no field's work in common, the fields' own columns they all hold
    (`_Arrived.owned`), in the columns all of theirs hold, each field's layout the columns of it they all hold
    alike (`_agreed`), as the batch stacks their rows together; else the packed source's, else the default's,
    in the columns its source holds (`_source_columns`), by its own name where no one says what those are,
    past the column steps that project it. None in common, or some laid out and some not, reads as no field.
    An earlier `reading` carries them as it did (`_carried`), a join's layouts by their names, in the columns
    its packs made as it took them to (`_made`) where `made`, else as they make them (`Pack.columns`)."""
    stages = _written(pipeline.source, pipeline.stages[:pipeline.batch_at])
    # The columns a pack makes, a stage's or a packed source's: as the reading took them to (`_made`) where
    # `made`, else as packs make them.
    inventory = reading if made else WorkBalance.CARRIED

    def carried(fields: Sequence[str], columns: Sequence[str], past: Sequence[Written],
                layouts: Mapping[str, Layout | None] | None = None) -> _Arrived:
        # The current reading gives the steps `past` the facts the rows hold before them; an earlier one
        # gives them none of those (`_carried`).
        before = stages[:len(stages) - len(past)]
        stated = _stated(pipeline, before) if carry and reading == WorkBalance.CARRIED else {}
        # Rows a step made unknown are read by the names their producer gave them, as before.
        moved = _carried(fields, columns, past, stated, reading=reading, layouts=layouts) if carry else None
        return moved or _Arrived(laid=False, fields=tuple(fields), held=frozenset(columns))

    if lays_out_windows(stages):
        return _Arrived(laid=True)
    if packs := [(at, stage) for at, stage in enumerate(stages) if isinstance(stage, Pack)]:
        at, pack = packs[-1]
        return carried(pack.fields, _made(pack, inventory), stages[at + 1:])
    if nested := children(pipeline):
        arrived = [_arriving(child, carry=carry, reading=reading, made=made) for child in nested]
        if all(each.laid for each in arrived):
            return _Arrived(laid=True)
        if any(each.laid for each in arrived):
            return _Arrived(laid=False)
        held = [field for field in arrived[0].fields if all(field in each.fields for each in arrived)]
        if not held:  # Where an earlier Dew refused the join (row 21342): the fields' own columns too.
            offered = [(*each.fields, *each.owned) for each in arrived]
            held = [field for field in offered[0] if all(field in names for names in offered)]
        if not held and reading == WorkBalance.CARRIED:
            # Chains holding no token field before the join, a step of the join's own making one, read as a
            # single chain's are, by the fields a step makes past them (row 21707: a join of caption chains
            # tokenized past it was refused, its candidates read before the tokenizer made `text`).
            held = list(TOKEN_FIELDS)
        columns = sorted(frozenset.intersection(*(each.held for each in arrived)))
        held = sorted(held, key=lambda field: field != TOKEN_FIELDS[0])
        if reading not in _BY_LAYOUT:
            return carried(held, columns, stages)
        # After the names their chains read work under, the fields' own columns they all hold, carried
        # through the join's own stages with them: read where none of those names survives them, no column
        # holding it and its layouts sharing none (each chain's another's), or the stages removing it, by
        # the columns of its own layout they all hold alike, else by its size.
        fields = [*held, *(field for field in arrived[0].owned if field not in held
                           and all(field in (*each.fields, *each.owned) for each in arrived))]
        return carried(fields, columns, stages, _agreed(fields, arrived))
    if isinstance(pipeline.source, PackedLayout):
        pack = pipeline.source.packed_layout()[0]
        return carried(pack.fields, _made(pack, inventory), stages)
    # Columns no one states are not guessed at: the default field, by its own name, its layout unknown, past
    # the column steps that project it; an earlier reading took it by that name as it was made.
    if (columns := _source_columns(pipeline.source)) is None:
        if reading not in _BY_LAYOUT:
            return carried(TOKEN_FIELDS, TOKEN_FIELDS, ())
        return carried(TOKEN_FIELDS, TOKEN_FIELDS, stages, dict.fromkeys(TOKEN_FIELDS))
    return carried(TOKEN_FIELDS, columns, stages)


def _stated(pipeline: Pipeline, before: Sequence[Written]) -> Mapping[str, object]:
    """The facts `pipeline`'s rows hold past `before`, the first of its written stages (`_written`): its
    corpora's, folded as every reader folds a combination's (`dew.data.facts.combined_facts`), or what its
    source states beneath the memory reads whose steps those stages begin with, past each of them
    (`facts_through`)."""
    source = pipeline.source
    if isinstance(source, Combined):
        return facts_through(combined_facts(source), before)
    while materialized(source):
        source = source.source
    return facts_through(stated(source), before)


def _source_columns(source: Source | Combined) -> tuple[str, ...] | None:
    """The columns an unpacked source's rows hold before its chain's stages (`_written`: a memory read's own
    among them): as it, or a source beneath the views that keep its rows' columns, states them
    (`dew.data.sources.base.stated`), or, of records held in memory, as the first holds them; None where none
    says."""
    if not isinstance(source, Source):
        return None
    for under in beneath(source, ("read", "selected", "described", "materialized")):
        held = fields_held(stated(under))
        if held:
            return held
        if isinstance(under, Memory):
            # Its first slot alone, never a scan: one missing, which a read leaves out, or bytes a step
            # of its chain decodes, says nothing of the columns (`dew.data.dataset.Records`).
            records = under.records("indexed")
            first = records[0] if len(records) else None
            return tuple(first) if isinstance(first, Mapping) else None
    return None


def balance_rules(pipeline: Pipeline) -> dict[str, str]:
    """The rules a balanced read's plan states (`dew.data.lowering._Build.rules`, docs/design/data.md): its
    dealing (`WorkBalance.DEALING`) where a chain's batch balances its rows, the work it reads of windows a
    step lays out itself (`WorkBalance.LAID`, `row_work_of`) where a balance reads it, and the field it reads
    by the name the rows arrive holding it under (`WorkBalance.CARRIED`) wherever that reads otherwise than
    a position naming no such rule would (`unmarked_field`), or a step of the program's own states its facts
    before the batch (`_carries`); none where no batch balances."""
    balances = [(chain, stage.balance) for chain in chains(pipeline) for stage in chain.stages
                if isinstance(stage, BatchStage) and stage.balance is not None]
    laid = any(balance.field is None and _arriving(chain).laid for chain, balance in balances)
    carried = any(balance.field is None and _carries(chain) for chain, balance in balances)
    return {**({"balance": WorkBalance.DEALING} if balances else {}),
            **({"balance_work": WorkBalance.LAID} if laid else {}),
            **({"balance_fields": WorkBalance.CARRIED} if carried else {})}


def _carries(chain: Pipeline) -> bool:
    """Whether a balance naming no field reads `chain`'s rows otherwise than a read restored to a position
    naming no rule would (`unmarked_field`): along another field, or by other columns of its layout; or
    whether a step of the program's own states its facts before the batch (`_opaque`), which no fresh plan
    reads as an earlier reading did, giving it None for its fields' shapes."""
    arrived = _arriving(chain)
    if arrived.laid or not arrived.fields:
        return False
    # A step of the program's own that states its facts is read by the current reading alone, never by the
    # earlier ones, which give it its fields with None for their shapes (row 21559's review).
    if _opaque(chain) or (unmarked := unmarked_field(chain)) is None:
        return True
    return _read(arriving_work(chain), arrived.held) != _read(RowWork(unmarked), arrived.held)


def _opaque(chain: Pipeline) -> bool:
    """Whether a stage before `chain`'s batch, its own or a chain's it combines, states its facts by code of
    the program's own (`dew.data.facts.declared_opaquely`)."""
    stages = _written(chain.source, chain.stages[:chain.batch_at])
    return any(map(declared_opaquely, stages)) or any(map(_opaque, children(chain)))


def _read(work: RowWork, held: frozenset[str]) -> tuple[str, Layout]:
    """The field `work` reads of rows holding the columns `held`, and the columns of its layout it reads:
    those it names, else those named after it (`dew.layout.token_fields`)."""
    named = tuple((part, f"{work.field}_{part}") for part in WORK if f"{work.field}_{part}" in held)
    return work.field, named if work.layout is None else work.layout


def row_work(row: Batch, work: RowWork) -> int:
    """`row`'s attention work: the sum of its documents' squared lengths in real tokens along `work.field`,
    read through its token layout as the decoder reads it (`dew.layout.token_layout`: the row's
    `Coordinates`, a laid row's, else its flat validity and segment ids; the columns of it `work` names, else
    those named after the field), or a laid window's documents as its step laid them out (`RowWork.laid`),
    segment 0 and invalid slots no document's; its real tokens squared where it names no documents, every
    slot real where nothing marks one invalid."""
    if work.laid:
        valid, segments = None, np.asarray(row[LAID_DOCUMENTS])
    else:
        valid, segments = token_layout(token_fields(row, work.field) if work.layout is None
                                       else {part: row[column] for part, column in work.layout}, xp=np)
    if segments is None:
        real = np.size(row[work.field]) if valid is None else int(np.count_nonzero(valid))
        return int(real) ** 2
    held = segments if valid is None else np.where(valid, segments, 0)
    ids = np.asarray(held).reshape(-1)
    lengths = np.bincount(ids[ids > 0]).astype(np.int64)
    return int(lengths @ lengths)


def balanced_order(works: Sequence[int], batch: int, balance: WorkBalance, window: int, *, shares: int = 1,
                   shards: int = 1) -> list[int]:
    """The places of a window's rows (each of `works`) in the order they are given: each step's `batch`
    rows over `shares` shares (each taking every `shares`-th) and `shards` row shards a share (each taking
    its consecutive rows), one contiguous block of like-ranked rows cut into contiguous strata across the
    shards (`WorkBalance.DEALING`, row 18905), so each place on a row shard holds a stratum of like work,
    alike on every shard. Its rows past its last whole step keep their order."""
    steps = len(works) // batch
    whole, spread = steps * batch, shares * shards
    ranked = sorted(range(whole), key=lambda place: (works[place], place))
    draws = np.random.default_rng([balance.seed & 0xFFFFFFFF, window])
    order = []
    places = batch // spread
    for step in map(int, draws.permutation(steps)):
        held = ranked[step * batch:(step + 1) * batch]
        dealt = [0] * batch
        for at in range(places):
            stratum = held[at * spread:(at + 1) * spread]
            for slot, place in zip(map(int, draws.permutation(spread)), stratum, strict=True):
                shard, share = divmod(slot, shares)
                dealt[(shard * places + at) * shares + share] = place
        order.extend(dealt)
    return order + list(range(whole, len(works)))


@dataclasses.dataclass(frozen=True)
class Dealing:
    """Where a balance's windows fall in the order it deals (`balanced_order`): from each stage's first record
    (`ramp`, a batch ramp's stages in the order's records, `dew.data.dataset.DataPartition.ramp`; the read's
    own `batch` from its first where none), windows of `steps` steps of the stage's batch, a stage's last
    holding the steps left of it. Each step a ramped run takes is then a step the balance dealt, its rows one
    set over any shares or row shards, so a position the run saves at any step resumes over any (rows 17112,
    17113: the balance dealt the run's batch, which a ramp's smaller steps cut part way)."""

    steps: int
    batch: int
    ramp: tuple[Stage, ...] = ()

    @functools.cached_property
    def _stages(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Each stage's first record, its batch and its first window's number."""
        stages = self.ramp or (Stage(self.batch, 0),)
        starts, batches, numbers, number = [], [], [], 0
        for stage, after in zip(stages, (*stages[1:], None), strict=True):
            starts.append(stage.records)
            batches.append(stage.batch)
            numbers.append(number)
            if after is not None:
                number += -(-(after.records - stage.records) // (self.steps * stage.batch))
        return tuple(starts), tuple(batches), tuple(numbers)

    def window(self, number: int) -> tuple[int, int, int]:
        """The `number`th window's first record, the records it holds and the batch each of its steps
        takes."""
        starts, batches, numbers = self._stages
        at = bisect.bisect_right(numbers, number) - 1
        start = starts[at] + (number - numbers[at]) * self.steps * batches[at]
        size = self.steps * batches[at]
        return start, size if at + 1 == len(starts) else min(size, starts[at + 1] - start), batches[at]

    def holding(self, index: int) -> int:
        """The number of the window holding the order's record `index`."""
        starts, batches, numbers = self._stages
        at = bisect.bisect_right(starts, index) - 1
        return numbers[at] + (index - starts[at]) // (self.steps * batches[at])

    def block(self, index: int) -> tuple[int, int]:
        """The first record and the records of the window holding record `index`
        (`dew.data.completion.Blocks`)."""
        start, size, _ = self.window(self.holding(index))
        return start, size


@dataclasses.dataclass(frozen=True)
class Balanced(WindowOrder):
    """A balance's window order (`dew.data.ordering.WindowOrder`): each window of `balance.steps` steps where
    `dealing` places it given in its balanced order (`balanced_order`), each row's work read of `work`,
    over `shares` shares of `shards` row shards each; it reads its windows whole, as it orders them by what
    their rows hold."""

    balance: WorkBalance
    dealing: Dealing
    work: RowWork
    shares: int = 1
    shards: int = 1
    name: ClassVar[str] = "WorkBalancedDatasetIterator"

    def sized(self, window: int) -> int:
        return self.dealing.window(window)[1]

    def given(self, records: list[Batch], window: int) -> list[Batch]:
        works = [row_work(row, self.work) for row in records]
        batch = self.dealing.window(window)[2]
        return [records[place] for place in balanced_order(works, batch, self.balance, window,
                                                            shares=self.shares, shards=self.shards)]


class WorkBalanced(pygrain.IterDataset[Batch]):
    """A stream of a share's rows, each window of `balance.steps` steps where `dealing` places it given in its
    balanced order (`Balanced`) over the share's `shards` row shards, each row's work read of `work`;
    over `shares` shares where the stream is the whole read's (an elastic read's, each share keeping every
    `shares`-th row). Its windows are read and its position saved as a window shuffle's
    (`dew.data.ordering.Windowed`)."""

    def __init__(self, parent: pygrain.IterDataset[Batch], balance: WorkBalance, dealing: Dealing,
                 work: RowWork, *, shares: int = 1, shards: int = 1):
        super().__init__(parent)
        self._rows, self._order = parent, Balanced(balance, dealing, work, shares, shards)

    def __iter__(self) -> Windowed:
        return Windowed(self._rows.__iter__(), self._order)


class WorkBalancedRows[Item](Placed[Item]):
    """A global order's `given` items, each window of `balance.steps` steps where `dealing` places it (over
    `shares` shares, each cutting every `shares`-th, of `shards` row shards each) given in the balanced order
    of the `rows` at their places (`balanced_order`), each row's work read of `work`: the order's rows
    themselves, or a twin of their draws a phase continuing a corpus reads (`dew.data.compile._drawn_order`).
    A window's order is made as an item of it is first asked and kept while its items are asked, so no read
    holds more than one window's. Each step's rows are one set at any count of shares or shards, so a run
    resumed at another count trains them."""

    def __init__(self, given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance,
                 dealing: Dealing, work: RowWork, *, shares: int = 1, shards: int = 1):
        super().__init__(given)
        self._given, self._rows, self._balance, self._dealing = given, rows, balance, dealing
        self._work, self._shares, self._shards = work, shares, shards
        self._window: tuple[int, int, list[int]] | None = None

    def __len__(self) -> int:
        return len(self._given)

    def placed(self, index: int) -> int:
        number = self._dealing.holding(index)
        # One snapshot of a window's order: loading threads ask items of other windows at once.
        dealt = self._window
        if dealt is None or dealt[0] != number:
            start, size, batch = self._dealing.window(number)
            held = range(start, min(start + size, len(self._rows)))
            # A row the read drops (None) holds no work.
            works = [0 if (row := self._rows[at]) is None else row_work(row, self._work) for at in held]
            dealt = number, start, balanced_order(works, batch, self._balance, number,
                                                  shares=self._shares, shards=self._shards)
            self._window = dealt
        _, start, order = dealt
        return start + order[index - start]


type Repeats = Literal["marked", "kept", "untrained"]
"""How a filled batch's repeats stand among its items (`Filled`): the read's own rows each saying whether it
is real (`VALID_ROWS`, "marked"), a repeat consuming nothing; a twin's rows, which deal as the read's do, as
they are ("kept"); a twin's places, a repeat none ("untrained"), for a repeat trains no place of its
corpus."""


class Filled(IndexedRows[Batch]):
    """`rows` in batches of `size`, the short last one filled out with repeats of its own rows as the read
    fills a short batch (`dew.data.dataset.FilledBatch`, `dew.batch.padded_rows`), so each batch the stages
    after the batch deliver holds `size` rows wherever they deliver it (`Delivered`), its repeats standing as
    `repeats` says."""

    def __init__(self, rows: pygrain.MapDataset, size: int, *, repeats: Repeats):
        super().__init__(rows)
        self._rows, self._size, self._repeats = rows, size, repeats
        self._whole, self._tail = divmod(len(rows), size)

    def __len__(self) -> int:
        return (self._whole + bool(self._tail)) * self._size

    def record(self, index: int) -> Batch | None:
        # A raw index past the rows' length reads the epoch it stands in, as its parent wraps them.
        epoch, local = divmod(index, len(self))
        batch, place = divmod(local, self._size)
        held = self._size if batch < self._whole else self._tail
        row = self._rows[epoch * len(self._rows) + batch * self._size + place % held]
        if row is None or self._repeats == "kept":
            return row
        if self._repeats == "untrained":
            return row if place < held else None
        return marked(row, real=place < held)


def marked(row: Batch, *, real: bool) -> Batch:
    """`row` saying whether it is real (`VALID_ROWS`), as a filled batch's rows say (`FilledBatch`): a repeat
    filling a short batch out consumes, refuses and draws nothing, its private counts none
    (`dew.data.completion.ROWS`) and its batch column's none, and a row already marked a repeat stays one."""
    real = real and bool(np.all(row.get(VALID_ROWS, True)))
    repeat = not real and CONSUMED in row
    counted = ROWS.on(row, 0, 0, {}, (), counted=False, drawing=False) if repeat else row
    held = {**counted, VALID_ROWS: np.asarray(real)}
    if not real and EXAMPLES_CONSUMED in row:
        held[EXAMPLES_CONSUMED] = np.zeros_like(np.asarray(row[EXAMPLES_CONSUMED]))
    return held


@dataclasses.dataclass(frozen=True)
class _Filled(pygrain.MapTransform):
    """A stream's batch of rows (a list, `_delivered_stream`) of `size` rows, a short one filled out with
    repeats of its own as `Filled` fills one, every row marked (`marked`)."""

    size: int

    def map(self, element: list[Batch]) -> list[Batch]:
        held = len(element)
        return [marked(element[place % held], real=place < held) for place in range(self.size)]


class Delivered[Item](Placed[Item]):
    """`rows`, whole batches of `size` (`Filled`), in the order the stages after their batch deliver them,
    row by row: `order`, each delivered batch's place among the batches `rows` make (a shuffle's, a slice's,
    a take's, a repeat's draws of them), as many rows as its batches hold, without end where it has none. A
    balance a ramp's steps deal reads its rows so (`delivered`)."""

    def __init__(self, rows: pygrain.MapDataset, order: pygrain.MapDataset, size: int):
        super().__init__([rows, order])
        self._rows, self._order, self._size = rows, order, size

    def __len__(self) -> int:
        batches = len(self._order)
        return sys.maxsize if batches == sys.maxsize else batches * self._size

    def placed(self, index: int) -> int:
        slot, place = divmod(index, self._size)
        return int(np.asarray(self._order[slot])) * self._size + place


DELIVERED = "batches-delivered"
"""How a ramped balance whose batches a stage after them moves deals its rows (`derived.balance_order`): in
the order its batches are delivered, whole batches each, a short one filled (`delivered`), its positions
those of that order and of the reads that make it."""


def dealt_after(pipeline: Pipeline, *, ramped: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The stages written after `pipeline`'s balanced batch, split where its balance deals its rows, each
    side in its written order (docs/design/data.md, the `balance` rule): those that move the read's
    batches before it deals them, where a batch ramp's steps, which it deals out of those batches, cut
    them (`ramped`, `delivered`); and those that run on the batches it deals, at their places in its
    order, every other one: unramped, every stage after the batch, a stage moving batches moving the
    dealt ones. One plan, which the indexed read (`delivered`) and the elastic read
    (`_delivered_stream`, `dew.data.lowering._Build.elastic_batches`) both run."""
    from dew.data.lowering import _MOVES

    after = pipeline.after_batch
    moving = tuple(at for at in after if ramped and pipeline.fixed_batch.balance is not None
                   and isinstance(pipeline.stages[at], _MOVES))
    return moving, tuple(at for at in after if at not in moving)


def delivers(pipeline: Pipeline) -> bool:
    """Whether a ramped read of `pipeline` deals its balance in its batches' delivery order, whole batches
    each, a short one filled (`delivered`): a balanced batch some stage after moves (`dealt_after`)."""
    return bool(dealt_after(pipeline, ramped=True)[0])


def _delivered_as(rows: pygrain.MapDataset, *, order: pygrain.MapDataset, size: int) -> pygrain.MapDataset:
    return Delivered(rows, order, size)


def delivered(build: _Build, rows: pygrain.MapDataset, pipeline: Pipeline, partition: DataPartition,
              size: int, *, counted: bool = True, repeats: Repeats | None = None
              ) -> tuple[pygrain.MapDataset, tuple[int, ...]]:
    """A global order's `rows` in the order the stages after its batch of `size` deliver them (`Delivered`),
    where a batch ramp's steps, which a balance deals, cut them (`DataPartition.ramp`): the places the stages
    that move its batches (`_MOVES`) draw over their numbers, a short last batch filled as the read fills one
    (`Filled`, its repeats as `repeats` says: marked where `counted`, the read's own rows, else kept), each
    rows' counts held where the stage holds
    a batch's (`dew.data.completion`, a row at a time, over the batches a window draws; none where not
    `counted`); and the stages after the batch left to run on the batches the balance deals, in their
    written order (`dealt_after`). With no ramp, or no stage that moves the batches, `rows` as they are,
    every stage after the batch left to run on the dealt batches."""
    placing, dealt = dealt_after(pipeline, ramped=bool(partition.ramp))
    if not placing:
        return rows, dealt
    if len(rows) != sys.maxsize and len(rows) % size:
        # A short last batch dropped where the batch drops it, else filled as the read fills one.
        drop = pipeline.fixed_batch.drop_remainder
        kind: Repeats = repeats or ("marked" if counted else "kept")
        rows = rows[: len(rows) // size * size] if drop else Filled(rows, size, repeats=kind)
    for at in placing:
        # The batches' numbers: as many as the rows make, or, where they never end, an order of them that
        # never does either.
        batches = pygrain.MapDataset.range(sys.maxsize if len(rows) == sys.maxsize else len(rows) // size)
        order = build.placed(batches, pipeline, partition, (at,), counted=False)
        stage = pipeline.stages[at]
        window = stage.window if isinstance(stage, Shuffle) else None
        hold = build.held(pipeline, at) if counted and isinstance(stage, Shuffle) else None
        if hold is None:
            rows = Delivered(rows, order, size)
        else:
            blocks = evenly(None if window is None else window * size)
            placing_order = functools.partial(_delivered_as, order=order, size=size)
            rows = released_in_place(rows, placing_order, hold, ROWS, blocks=blocks)
    return rows, dealt


class _WholeBatches(pygrain.IterDataset[list[Batch]]):
    """A stream's whole batches (`_delivered_stream`), handed on as they come. One cursor at the boundary the
    stages moving the batches read: its own, tagged (`BATCHES_TAG`), its batches' position beside the tag as
    Grain nests a parent's, restored by them unchanged, whatever fields their stages add as they read (row
    17477: a Grain stage's field added after its first read refused the position). A position without the
    tag is another read's, refused."""

    def __init__(self, parent: pygrain.IterDataset[list[Batch]]):
        super().__init__(parent)
        self._batches = parent

    def __iter__(self) -> pygrain.DatasetIterator[list[Batch]]:
        return _WholeBatchesIterator(self._batches.__iter__())


BATCHES_TAG = "dew.delivered_batches"
"""The tag of the delivered batches' own position (`_WholeBatches`), beside their batches' under `parent`."""


class _WholeBatchesIterator(pygrain.DatasetIterator[list[Batch]]):
    def __init__(self, parent: pygrain.DatasetIterator[list[Batch]]):
        super().__init__(parent)
        self._batches = parent

    def __next__(self) -> list[Batch]:
        return next(self._batches)

    def get_state(self) -> Mapping[str, object]:
        return {"parent": self._batches.get_state(), BATCHES_TAG: 1}

    def set_state(self, state: Mapping[str, object]) -> None:
        parent = state.get("parent")
        if not (set(state) == {"parent", BATCHES_TAG} and state[BATCHES_TAG] == 1
                and isinstance(parent, Mapping)):
            raise ValueError("the saved position at this read's delivered batches is no position of "
                             "them; resume it with the chain that saved it")
        self._batches.set_state(parent)

    def close(self) -> None:
        self._batches.close()


@dataclasses.dataclass(frozen=True)
class _Rows(gx.FlatMapTransform):
    """A chunk of a stream's rows (a list, `_delivered_stream`) given row by row again."""

    max_fan_out: int

    def flat_map(self, element: list[Batch]) -> list[Batch]:
        return element


def _delivered_stream(build: _Build, rows: pygrain.IterDataset, pipeline: Pipeline, over: DataPartition,
                      size: int) -> pygrain.IterDataset:
    """An elastic read's whole order of `rows` as `delivered`'s, a stream: batches of `size` rows, a short
    last one dropped where the batch drops it, else filled as the read fills one, every row marked
    (`_Filled`), each batch kept whole through every stage after the batch that moves its batches
    (`dealt_after`), in their order, then given row by row; each rows' counts held a row at a time where the
    last stage that holds a batch's does (`Completed`)."""
    from dew.data.lowering import _as_iter

    drop = pipeline.fixed_batch.drop_remainder
    placing, _ = dealt_after(pipeline, ramped=True)
    batched = _as_iter(rows, build.loading).batch(size, drop_remainder=drop, batch_fn=list)
    # Whole batches, so the batches the stages move hold their rows, and their marks, wherever they go.
    placed = batched if drop else batched.map(_Filled(size))
    holds = [build.held(pipeline, at) for at in placing if isinstance(pipeline.stages[at], Shuffle)]
    hold = next((held for held in reversed(holds) if held is not None), None)
    if hold is not None:
        # Each row numbered before its batch moves, so the counts it carries release where it is given.
        numbered = Numbered(gx.FlatMapIterDataset(placed, _Rows(size)), reach=hold.reach)
        placed = numbered.batch(size, batch_fn=list)
    else:
        placed = _WholeBatches(placed)
    for at in placing:
        placed = build.stage(placed, pipeline.stages[at], pipeline, over, at, counted=False)
    rows = gx.FlatMapIterDataset(_as_iter(placed, build.loading), _Rows(size))
    return rows if hold is None else Completed(rows, ROWS)


def streamed(build: _Build, rows: pygrain.IterDataset, pipeline: Pipeline, partition: DataPartition,
             over: DataPartition | None) -> pygrain.IterDataset:
    """A training stream's `rows`, dealt among each step's row shards by their work where its batch says how
    (`BatchStage.balance`), before they are counted as delivered: its share's batch of them a step
    (`partition`'s) over its row shards, or an elastic read's whole order's over the shares and row shards
    of its readers' partition (`over`). Each count of the examples its rows carry is released once its every
    row is given where the held decision says (`_Build.held`, `dew.data.completion`), as a shuffle's is."""
    batching = pipeline.fixed_batch
    balance = batching.balance
    assert balance is not None, "a balanced read's batch states its balance"
    batch, work = partition.rows(batching.size), row_work_of(balance, pipeline, build.unnamed)
    shares, shards = (1, partition.row_multiple) if over is None else (over.count, over.row_multiple)
    # An elastic read deals its whole order, which a batch ramp steps (`DataPartition.ramp`), in the order its
    # batches are delivered (`delivered`); no ramp reads a share's own stream.
    dealt = Dealing(balance.steps, batch, () if over is None else over.ramp)
    if over is not None and over.ramp and delivers(pipeline):
        rows = _delivered_stream(build, rows, pipeline, over, batching.size)
    if (hold := build.held(pipeline, pipeline.batch_at)) is None:
        return WorkBalanced(rows, balance, dealt, work, shares=shares, shards=shards)
    units = Numbered(rows, reach=build.holding(pipeline, pipeline.batch_at, hold, apart=False).reach)
    return Completed(WorkBalanced(units, balance, dealt, work, shares=shares, shards=shards))


def ordered(build: _Build, rows: pygrain.MapDataset, pipeline: Pipeline, partition: DataPartition
            ) -> pygrain.MapDataset:
    """A global order's `rows`, balanced whole by block before it is cut into shares, each share's rows dealt
    among its row shards as it cuts them (`WorkBalancedRows`): each step one set of rows at any count of
    readers, and a resume seeks into its batches as the run read them. The examples whose rows the balance
    deals out of their order are credited where their last is drawn, in place (`released_in_place`)."""
    stage = pipeline.fixed_batch
    balance = stage.balance
    assert balance is not None, "a balanced order's batch states its balance"
    work = row_work_of(balance, pipeline, build.unnamed)

    def order(given: pygrain.MapDataset) -> pygrain.MapDataset:
        return dealt_rows(given, rows, balance, work, partition, stage.size)

    hold = build.held(pipeline, pipeline.batch_at)
    if hold is None:
        return order(rows)
    return released_in_place(rows, order, build.holding(pipeline, pipeline.batch_at, hold, apart=True),
                             blocks=Dealing(balance.steps, stage.size, partition.ramp).block)


def dealt_rows(given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance, work: RowWork,
               partition: DataPartition, size: int) -> WorkBalancedRows:
    """A global order's `given` rows balanced whole by block of `rows`' work in batches of `size`, as
    `partition`'s readers cut them (`WorkBalancedRows`): each window where the steps its ramp takes of the
    order place it (`Dealing`), each share's rows dealt among its row shards. The one dealing a read of the
    order (`ordered`) and its twin of draws (`dew.data.compile._drawn_order`) take (row 17633: the twin dealt
    the rows as one share would)."""
    return WorkBalancedRows(given, rows, balance, Dealing(balance.steps, size, partition.ramp), work,
                            shares=partition.count, shards=partition.row_multiple)
