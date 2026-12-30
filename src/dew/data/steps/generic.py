"""Field selection, formatting and record filtering, steps any chain takes."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import grain.python as grain
import jax
import numpy as np

from dew._records import record
from dew.batch import Batch


def aligned(element: Batch, fields: tuple[str, ...], beside: tuple[str, ...] = ()) -> Batch:
    """`element`'s `fields`, which hold one entry a token of the record and so one length, as arrays,
    beside its `beside` fields, on axes of their own and read as they are. A record whose fields
    differ in length is refused: packed or cut into windows, each field would be cut at other places,
    one field's tokens standing beside another's from elsewhere, which no reader tells."""
    tokens = {name: np.asarray(element[name]) for name in fields}
    if len(set(map(len, tokens.values()))) > 1:
        lengths = {name: len(value) for name, value in tokens.items()}
        raise ValueError(f"a record's token fields {list(fields)} hold one entry a token, so one length; "
                         f"this record's hold {lengths}")
    tokens.update((name, element[name]) for name in beside)
    return tokens


@dataclasses.dataclass(frozen=True)
class Fields(grain.MapTransform):
    """A record's fields `names` (every field where None), renamed by `rename`, without `remove`.
    `bookkeeping` keeps Dew's own record of the record (`_dew_*`) whatever the projection keeps,
    its counted targets among it (`dew.data.steps.text.rebound`), as a pipeline's column steps do;
    a projection Dew reads for a packer keeps exactly the fields it names."""

    names: tuple[str, ...] | None = None
    rename: tuple[tuple[str, str], ...] = ()
    remove: tuple[str, ...] = ()
    bookkeeping: bool = False

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """The shapes of the fields kept, under their new names."""
        return {**facts, "fields": self._project(record(facts.get("fields", {}), "fields"), known=True)}

    def moved(self, name: str) -> str | None:
        """The name this step leaves a record's field `name` under, None where it drops it."""
        if (self.names is not None and name not in self.names) or name in self.remove:
            return None
        return dict(self.rename).get(name, name)

    def _project(self, row: Mapping, *, known: bool = False) -> dict:
        # Facts may be partial; a real row must have every requested/renamed field.
        names = row if self.names is None else self.names
        kept = {name: row[name] for name in names if name not in self.remove and (not known or name in row)}
        if not self.rename:
            return kept
        renamed = dict(self.rename)
        projected = {name: value for name, value in kept.items() if name not in renamed}
        projected.update((new, kept[old]) for old, new in self.rename if not known or old in kept)
        return projected

    def map(self, element: Batch) -> Batch:
        projected = self._project(element)
        if self.bookkeeping:
            from dew.data.steps.text import rebound

            projected.update((k, v) for k, v in element.items() if k.startswith("_dew_")
                             and k not in projected)
            names = element.keys() if self.names is None else self.names
            kept = {key for key in names if key not in self.remove}
            projected.update(rebound(element, kept, dict(self.rename)))
        return projected


@dataclasses.dataclass(frozen=True)
class Coordinated(grain.MapTransform):
    """A packed training or validation batch with each window's documents as
    the model reads them: the `<ids>_segment_ids` and `<ids>_positions` a
    packer writes for its `fields` become `<ids>_coordinates`, the model's
    `dew.layout.Coordinates` built on the host, holding at most
    `max_segments` documents a row, or as many as a window holds tokens where
    None (static, so a compiled step is specialized to it). A window holding
    more than its read declared is refused, which a sequence kernel would run
    into its neighbours' sequences. `ids` is the packed ids field, the first
    of `fields`. A read whose objective lays its windows out itself (`dew.data.pipeline.LaysOutWindows`: a
    decision's rows) states their bound alone (`dew.layout.SegmentBound`), as `<ids>_bound`."""

    fields: tuple[str, ...]
    max_segments: int | None

    def __post_init__(self):
        # Whether the read lays its windows out (`laid`): derived from the chain's own steps (a step over
        # its windows that lays them out), which its plan describes, so no field of the step's: its
        # statement, every field of it, reads as a plan main saved states it.
        object.__setattr__(self, "_laid_out", True)

    @classmethod
    def laid(cls, fields: tuple[str, ...], max_segments: int | None, laid_out: bool) -> Coordinated:
        """The step over `fields`' windows, which the read lays out where `laid_out`, else states their
        bound alone, its objective laying them out itself (`dew.data.pipeline.LaysOutWindows`)."""
        made = cls(fields, max_segments)
        object.__setattr__(made, "_laid_out", laid_out)
        return made

    @property
    def laid_out(self) -> bool:
        """Whether the read lays its windows out (`laid`), held beside the step's fields."""
        return bool(vars(self)["_laid_out"])

    def map(self, element: Batch) -> Batch:
        from dew.layout import SegmentBound, coordinates

        ids = self.fields[0]
        if f"{ids}_segment_ids" not in element:
            # A batch read without the training packing (a validation set of whole rows).
            return element
        segments = np.asarray(element[f"{ids}_segment_ids"])
        held = int(segments.max(initial=0))
        if self.max_segments is not None and held > self.max_segments:
            raise ValueError(f"a packed {ids} window holds {held} documents, past the {self.max_segments} "
                             "its read declares (Coordinates.max_segments)")
        packing = {f"{field}_{part}" for field in self.fields for part in ("segment_ids", "positions")}
        if not self.laid_out:
            return {**{name: value for name, value in element.items() if name not in packing},
                    f"{ids}_bound": SegmentBound(self.max_segments)}
        if f"{ids}_positions" not in element:
            raise ValueError(f"a packed {ids} window holds its segment ids and no positions, which its "
                             "model's coordinates are laid out by")
        laid = coordinates(segments=segments, positions=element[f"{ids}_positions"],
                           max_segments=self.max_segments, right_padded=True, xp=np)
        return {**{name: value for name, value in element.items() if name not in packing},
                f"{ids}_coordinates": laid}


@dataclasses.dataclass(frozen=True)
class Formatting(grain.MapTransform):
    def map(self, element: Batch) -> Batch:
        fields = record(element, "dataset row")
        held: Batch = {}
        for name, value in fields.items():
            if isinstance(value, Mapping):
                held[name] = self.map(value)
            elif value is None or isinstance(value, (str, bytes)):
                held[name] = value
            else:
                array = np.asarray(value)
                if array.dtype.hasobject:
                    raise ValueError(f"field {name!r} has variable shapes; add a preprocessing step")
                if array.dtype.kind in "biufc":
                    dtype = np.dtype(jax.dtypes.canonicalize_dtype(array.dtype))
                    if dtype.kind in "iu" and array.size:
                        bounds = np.iinfo(dtype)
                        if np.any((array < bounds.min) | (array > bounds.max)):
                            raise ValueError(f"field {name!r} is outside the {dtype} range")
                    array = array.astype(dtype)
                held[name] = array
        return held
