"""A `CausalTransformer`'s recompute ladder: the rung above its remat policy that keeps less of what its
layers mark (`more`, `marked_residuals`), the host-offloaded sibling of the ladder's top, and a recorded
rung restored. The decoder's methods of these names read them here."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from dew._records import JSON

from ..mixers import AttentionMixer
from ..protocols import RUNG_SCOPE, RecomputeStatement
from ..residuals import MLP_RESIDUALS, RESIDUALS, Residual
from .decoder_block import (
    DECODER_REMAT,
    REMAT_POLICIES,
    RETIRED_RUNGS,
    RematPolicy,
    recomputed_inside,
    remat_record,
)

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer

def standing(policy: RematPolicy | None) -> RematPolicy | None:
    """The rung of `DECODER_REMAT` `policy` stands at: itself; a rung an earlier ladder climbed to
    (`RETIRED_RUNGS`), at the rung that took its place; a save list a fit's walk kept more names beside
    (`dew.training.keeping`), at its base, the rung with no recompute list whose saves and offloads it holds
    with the most saves; None off the ladder, or where two rungs could be its base."""
    if policy is None or policy in DECODER_REMAT:
        return policy
    if policy in RETIRED_RUNGS:
        return RETIRED_RUNGS[policy]
    if not policy.listed:
        return None
    bases = [rung for rung in DECODER_REMAT if rung is not None and rung.listed
             and set(rung.save) <= set(policy.save) and set(rung.offload) <= set(policy.offload)]
    most = max((len(rung.save) for rung in bases), default=None)
    found = [rung for rung in bases if len(rung.save) == most]
    return found[0] if len(found) == 1 else None


def passes_more[D: CausalTransformer](decoder: D) -> D | None:
    """The place past the decoder's own its `auto` loop's passes move to (`Loop.planned_remat`, their one
    owner), None where its loop is no `auto` one or recomputes each pass whole already: from passes kept
    whole, each pass recomputed with its sub-blocks spanned (`layer_policy`'s `spanned_local`, each replayed
    once outside its layers' checkpoint, where a pass recomputed whole replays its layers twice: once to
    recover their inputs, again in their backwards) where its layers' rung spans them (`spans`), else each
    pass recomputed whole; from spanned sub-blocks, each pass recomputed whole (row 17771). Its layers' rung
    (`remat`) stays theirs throughout."""
    loop = decoder.loop
    if loop is None or loop.remat != "auto" or loop.planned_remat == "whole":
        return None
    planned = "spanned" if loop.planned_remat is None and spans(decoder.remat) else "whole"
    return decoder.clone(loop=dataclasses.replace(loop, planned_remat=planned))


def spans(policy: RematPolicy | None) -> bool:
    """Whether a loop's passes recomputed under `policy` span their sub-blocks apart (`passes_more`): a save
    list not spanned already (`RematPolicy.listed`), whose checkpoint each pass would replay a second time."""
    return isinstance(policy, RematPolicy) and policy.listed


def layer_policy(decoder: CausalTransformer) -> RematPolicy | None:
    """The policy its layers recompute by: its rung (`remat`), its sub-blocks spanned
    (`RematPolicy.spanned_local`) where its `auto` loop's passes are (`Loop.planned_remat`'s 'spanned'),
    derived from that one owner of the passes' place, never stored beside it."""
    policy, loop = decoder.remat, decoder.loop
    if loop is not None and loop.remat == "auto" and loop.planned_remat == "spanned" and spans(policy):
        assert isinstance(policy, RematPolicy)
        return dataclasses.replace(policy, spanned_local=True)
    return policy


def more[D: CausalTransformer](decoder: D) -> D | None:
    """One place up its ladder: its `auto` loop's passes first (`passes_more`), then one rung up
    `DECODER_REMAT`, past any rung that keeps nothing more of the names these layers mark than the rung above
    it (`MixerBase.marks`), whose step would compile the same; None at the top, off the ladder, or where the
    top keeps what this rung keeps, so no rung above holds less."""
    if (moved := passes_more(decoder)) is not None:
        return moved
    # A rung an earlier ladder climbed to (`restored`) or a jump's kept save list stands where its rung
    # stands (`standing`), each rung above compared with what it keeps itself.
    own = decoder.remat
    stands = standing(own)
    # A kept save list holds more than its base, so its base is the next rung to try; a rung, or a retired
    # rung's successor, climbs past itself.
    keeper = own is not None and own not in DECODER_REMAT and own not in RETIRED_RUNGS
    if (own is not None and stands is None) or (not keeper and stands not in DECODER_REMAT[:-1]):
        return None
    marked = marked_residuals(decoder)

    def kept(policy: RematPolicy | None) -> tuple[frozenset[str], ...] | None:
        """What `policy` does with the names these layers mark: None where it recomputes none of
        them and keeps the rest, as no remat does; else what it saves, offloads, and has the layers
        recompute in their own backwards (`recomputed_inside`, the block's own statement of it: a
        recompute rung's names, `full`'s in-context memory chunks; train 933 F2, 936 F3)."""
        inside = frozenset(recomputed_inside(policy)) & marked
        if policy is None or (policy.recompute and not inside):
            return None
        return frozenset(policy.save) & marked, frozenset(policy.offload) & marked, inside

    index = DECODER_REMAT.index(stands) + (0 if keeper else 1)
    while (index < len(DECODER_REMAT) - 1
           and kept(DECODER_REMAT[index]) in (kept(own), kept(DECODER_REMAT[index + 1]))):
        index += 1
    if kept(DECODER_REMAT[index]) == kept(own):
        return None
    return decoder.clone(remat=DECODER_REMAT[index])


def offloaded[D: CausalTransformer](decoder: D) -> D | None:
    """At the ladder's top ('full'), the decoder that keeps what 'minimal' saves in pinned host memory
    ('minimal_offloaded'): as many device bytes as 'full' (tests/test_remat_rungs.py's `_saved`), the
    recompute of 'minimal' and its residuals over the host link (row 1932); else None."""
    if decoder.remat != DECODER_REMAT[-1]:
        return None
    return decoder.clone(remat=REMAT_POLICIES['minimal_offloaded'])


def record(decoder: CausalTransformer) -> JSON:
    """The decoder's place as a checkpoint records it: its rung's record (`remat_record`), beside its `auto`
    loop's resolved passes where a search resolved them (`Loop.planned_remat`), as `{"rung": ..., "passes":
    ...}`; its rung's alone otherwise, as every record before them."""
    rung, loop = remat_record(decoder.remat), decoder.loop
    if loop is None or loop.remat != "auto" or loop.planned_remat is None:
        return rung
    return {"rung": rung, "passes": loop.planned_remat}


def rung_of(record: JSON) -> JSON:
    """A record's rung (`record`'s), its loop's passes set aside."""
    return record["rung"] if isinstance(record, dict) and set(record) == {"rung", "passes"} else record


def statement(decoder: CausalTransformer) -> RecomputeStatement:
    """What the decoder's rung recomputes (`RecomputeStatement`): its blocks' forward values (`RUNG_SCOPE`,
    which each block runs under), by the names its policy keeps or recomputes; none where it runs no
    remat."""
    policy = decoder.remat
    if policy is None:
        return RecomputeStatement(RUNG_SCOPE, None)
    if policy.recompute:
        return RecomputeStatement(RUNG_SCOPE, None, frozenset(policy.recompute))
    return RecomputeStatement(RUNG_SCOPE, frozenset(policy.save))


def marked_residuals(decoder: CausalTransformer) -> frozenset[str]:
    """The `RESIDUALS` this decoder's layers can mark: each layer's mixer kind's
    (`MixerBase.marks`, every name where a kind does not say) and, where a layer, its
    gated cross-attention, a prediction depth or the drafter has a feed-forward, its
    (`MLP_RESIDUALS`, the dense MLP's and the experts' alike); and where its blocks norm each sublayer's
    input, those norms' outputs (`Residual.NORMED`, `decoder_block.prenormed`)."""
    types = decoder.per_layer_types
    kinds = decoder.layer_kinds(types)
    mixers = [kind.mixer or decoder.mixer for kind in kinds.values()]
    if any(mixer is not None and mixer.marks() is None for mixer in mixers):
        return frozenset(RESIDUALS)
    default = AttentionMixer.residuals or ()
    specs = decoder.layer_specs(types, kinds, decoder.layer_mixer)
    # A prediction depth's and the drafter's blocks each norm their attention's and feed-forward's inputs.
    drafts = bool(decoder.num_nextn_predict_layers or decoder.dspark is not None)
    feeds = any(spec.routed or spec.width or spec.cross is not None for spec in specs) or drafts
    marked = (default if mixer is None else mixer.marks() or () for mixer in mixers)
    # A pre-norm runs where a layer norms its attention's input or has a feed-forward of its own.
    normed = decoder.pre_norms and (drafts or any(spec.attention_norm or spec.routed or spec.width
                                                  for spec in specs))
    names = (*((Residual.NORMED,) if normed else ()), *(MLP_RESIDUALS if feeds else ()))
    return frozenset(names).union(*marked)


def restored[D: CausalTransformer](decoder: D, record: JSON) -> D:
    """The decoder at the rung `record` names (`remat_record`) where it lies above the decoder's own on the
    ladder, as a checkpoint's recorded climb resumes; else the decoder as it is. A rung an earlier ladder
    climbed to (`RETIRED_RUNGS`) is restored as itself, so the resumed run computes what the run it continues
    did, and placed where the rung that took its place stands, on either side: a record naming it, or the
    decoder at it as a shape's earlier record left it. A save list a fit's walk kept more names beside is
    restored as itself, at its base's place (`standing`), every field it records its own (`remat_record`):
    one off the ladder (`RematPolicy.spanned_local`) leaves the decoder as it is. A record of an `auto` loop's
    passes (`record`) restores its rung so, then moves the passes to the recorded place where it lies past
    the decoder's own (`passes_more`), as the climb moved them before the rungs above."""
    if isinstance(record, dict) and set(record) == {"rung", "passes"}:
        order = (None, "spanned", "whole")
        moved = restored(decoder, record["rung"])
        while (moved.loop is not None and moved.loop.remat == "auto"
               and order.index(moved.loop.planned_remat) < order.index(record["passes"])
               and (step := passes_more(moved)) is not None):
            moved = step
        return moved

    def rank(policy: RematPolicy | None) -> int | None:
        stands = standing(policy)
        return None if policy is not None and stands is None else DECODER_REMAT.index(stands)

    named = next((rung for rung in (*DECODER_REMAT, *RETIRED_RUNGS) if remat_record(rung) == record), None)
    # A recorded save list of names this Dew knows, recomputing nothing by name, beside the policy's other
    # fields; any other record is off the ladder, the decoder kept as it is.
    known = {str(residual) for residual in Residual}
    fields = {field.name for field in dataclasses.fields(RematPolicy)}
    match record:
        case {"save": list(saves), "offload": list(offloads), **rest} if (
                named is None and not rest.get("recompute") and set(rest) <= fields
                and {str(name) for name in (*saves, *offloads)} <= known):
            named = dataclasses.replace(RematPolicy(), **rest,
                                        save=tuple(Residual(str(name)) for name in saves),
                                        offload=tuple(Residual(str(name)) for name in offloads))
        case _:
            pass
    here, there = rank(decoder.remat), None if named is None and record is not None else rank(named)
    if here is not None and there is not None and there > here:
        return decoder.clone(remat=named)
    return decoder
