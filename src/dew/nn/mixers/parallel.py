"""The parallel mixer kind: several token mixers reading one normed input side by side, their outputs
summed into the layer's one residual add, as a parallel hybrid's layer runs them (Falcon-H1's Mamba-2
beside its attention, FalconH1DecoderLayer.forward in modeling_falcon_h1.py)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.nn.backbones.decoder_block import ReadsMixing
from dew.nn.flops import counted_flops, parameter_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall, PredictionPhase, Reference
from dew.nn.kv_cache import CacheSpec, cache_of
from dew.nn.kv_rings import later_cache_of
from dew.nn.mixer_base import MixerBase, MixerContext, joined_lane_states
from dew.nn.pass_rules import in_branch
from dew.nn.precision import scaled
from dew.nn.protocols import (
    AttendsPassWindow,
    ProjectionGroup,
    ReadsReference,
    ReadsTrain,
    Routes,
    declared_groups,
    partitioned_routes,
    routed_children,
)

if TYPE_CHECKING:
    from dew.nn.protocols import IndexedMixer


@dataclasses.dataclass(frozen=True)
class ParallelBranch:
    """One mixer of a parallel layer: its module's `name` under the layer's mixer, the mixer kind it
    runs, and the factors its input and its output are scaled by (Falcon-H1's
    `attention_in_multiplier` and `ssm_in_multiplier` on the inputs, `attention_out_multiplier` and
    `ssm_out_multiplier` on the outputs), each a product in at least float32 rounded once to its
    operand's dtype (`dew.nn.precision.scaled`), as torch's product of a tensor and a Python float."""

    name: str
    mixer: MixerBase
    input_multiplier: float = 1.0
    output_multiplier: float = 1.0


class ParallelMixers(nn.Module):
    """The mixers of a parallel layer over one input: each reads the input times its branch's input
    multiplier, under the layer's call, and their outputs, each times its output multiplier, are summed
    in the branches' order (`ParallelMixer`). Every branch holds its own parameters, its own decode cache
    and its own routers under its name. A prediction depth's phase reaches the branches that read it
    (`MixerBase.reads_phase`), the rest running their ordinary call; a routing replay reaches the branches
    that route (`RoutesExperts`), each its own sites' records by their paths below it (`routed_sites`,
    `dew.nn.protocols.RoutesBySite`), or the one routed site a layer's single record."""

    branches: tuple[tuple[str, Callable[..., nn.Module], float, float, bool], ...]
    """Each branch's name, its mixer's factory, its input and output multipliers, and whether it reads a
    prediction phase."""

    def setup(self):
        self.mixers = tuple(factory(name=name) for name, factory, _, _, _ in self.branches)

    def branch_mixers(self) -> Mapping[str, nn.Module]:
        """Each branch's mixer, unbound, as its factory builds it, by name (`pass_rules.BranchedMixer`)."""
        return {name: factory(name=name, parent=None) for name, factory, _, _, _ in self.branches}

    @property
    def reads(self) -> frozenset[str]:
        """The `MIXING` fields every branch reads (`dew.nn.backbones.decoder_block.ReadsMixing`; one that
        declares none reads none): the call carries each to every branch, so a field one branch would not
        read is one the block refuses, rather than a restriction that branch would drop."""
        return frozenset.intersection(*(mixer.reads if isinstance(mixer, ReadsMixing) else frozenset()
                                        for mixer in self.mixers))

    @property
    def routes_experts(self) -> bool:
        """Whether a branch routes over experts (`dew.nn.protocols.RoutesExperts`), so the layer's routing
        replay reaches it."""
        return bool(self._routed())

    @property
    def routed_sites(self) -> frozenset[str]:
        """Its routed sites' paths below it: a routed branch's name, or a composed branch's sites below
        its name (`dew.nn.protocols.RoutesBySite`)."""
        return frozenset(site for name, sites in self._routed().items() for site in sites)

    @nn.nowrap
    def _routed(self) -> dict[str, tuple[str, ...]]:
        """The branches that route over experts, by name, each with its sites' paths below this mixer
        (`dew.nn.protocols.routed_children`)."""
        return routed_children({name: factory(parent=None) for name, factory, *_ in self.branches})

    @property
    def reads_train(self) -> bool:
        """Whether a branch takes the train flag (`dew.nn.protocols.ReadsTrain`)."""
        return any(isinstance(mixer, ReadsTrain) and mixer.reads_train for mixer in self.mixers)

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Its branches' work; the scalings and the sum are elementwise."""
        return self._branches_counted(counted_flops, lengths)

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Its branches' learned maps."""
        return self._branches_counted(parameter_flops, lengths)

    @nn.nowrap
    def later_pass_flops(self, lengths) -> float:
        """Its branches' later passes' work beyond each call's count, each attention reading its own first
        pass's keys beside its window's (`AttendsPassWindow`)."""
        return sum(mixer.later_pass_flops(lengths) for _, factory, *_ in self.branches
                   if isinstance(mixer := factory(parent=None), AttendsPassWindow))

    @nn.nowrap
    def _branches_counted(self, counter, lengths) -> float:
        """`counter`'s count of each branch, summed."""
        return sum(counter(factory(parent=None), lengths) for _, factory, *_ in self.branches)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """The packed groups its branches declare (`dew.nn.protocols.ProjectionSites`)."""
        return declared_groups(*self.mixers)

    @nn.nowrap
    def cache_spec(self, rows: int, *, of: Callable[[nn.Module, int], CacheSpec] = cache_of) -> CacheSpec:
        """Each branch's decode cache for `rows` rows under the branch's name (`of`), a branch that keeps
        none left out."""
        held = {name: of(mixer, rows) for mixer, (name, *_) in zip(self.mixers, self.branches, strict=True)}
        return {name: spec for name, spec in held.items() if spec}

    @nn.nowrap
    def later_cache_spec(self, rows: int) -> CacheSpec:
        """Each branch's decode cache in a loop's later pass (`kv_rings.later_cache_of`)."""
        return self.cache_spec(rows, of=later_cache_of)

    def __call__(self, x, call: MixerCall = PLAIN_CALL, *, train: bool = False,
                 prediction_phase: PredictionPhase = 'ordinary',
                 routes: Routes | tuple[Mapping[str, jax.Array], jax.Array | None] | None = None):
        records, covered = (None, None) if routes is None else routes
        parts = partitioned_routes(self._routed(), records, covered)
        total, head = None, 0
        for mixer, (name, _, into, out, phased) in zip(self.mixers, self.branches, strict=True):
            options = {
                **({'train': train} if isinstance(mixer, ReadsTrain) and mixer.reads_train else {}),
                **({'prediction_phase': prediction_phase} if phased and prediction_phase != 'ordinary'
                   else {}),
                **({'routes': parts[name]} if name in parts else {})}
            # A looped pass's reference (`ReadsReference`) reaches the branches that difference against it,
            # each its own heads' strengths in turn and its input scaled as the branch's own.
            given = call.reference
            if given is not None and isinstance(mixer, ReadsReference):
                heads, head = head, head + mixer.reference_heads
                given = Reference(scaled(given.x, into), given.strength[..., heads:head])
            branched_call = dataclasses.replace(call, reference=given if isinstance(mixer, ReadsReference)
                                                else None)
            branch = functools.partial(mixer, scaled(x, into), branched_call, **options)
            output = scaled(in_branch(call.kv_store, name, branch), out)
            total = output if total is None else total + output
        return total


class ReferencedParallelMixers(ParallelMixers):
    """A parallel layer with a branch that differences its attention against a looped pass's reference
    (`ReadsReference`, `ResidualReads.differential_attention`): its reference's heads each such branch's in
    the branches' order, which its call hands each its own (`ParallelMixers.__call__`), its reference's
    work theirs."""

    @property
    def reference_heads(self) -> int:
        return sum(mixer.reference_heads for mixer in self._referenced())

    @nn.nowrap
    def reference_flops(self, lengths, *, trained: bool = False) -> float:
        return sum(mixer.reference_flops(lengths, trained=trained) for mixer in self._referenced())

    @nn.nowrap
    def _referenced(self) -> tuple[ReadsReference, ...]:
        """Its branches' mixers, unbound, that difference against the reference."""
        return tuple(mixer for _, factory, *_ in self.branches
                     if isinstance(mixer := factory(parent=None), ReadsReference))


@dataclasses.dataclass(frozen=True)
class ParallelMixer(MixerBase):
    """Several mixer kinds side by side in one layer (`ParallelMixers`), each `ParallelBranch` its own
    mixer under its name, at the layer's geometry: a parallel hybrid, Falcon-H1's Mamba-2 beside its
    attention. What a branch keeps, reads or refuses, the layer keeps, reads or refuses: its cache, its
    layer's index (`reads_depth`, which the call hands every branch), its remat marks, its mixed serving
    step, its generation, a prediction depth's phase (`reads_phase`), and its routing replay, by its
    name."""

    branches: tuple[ParallelBranch, ...] = ()

    def __post_init__(self):
        names = [branch.name for branch in self.branches]
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError(f"a parallel mixer runs two or more branches of distinct names, got {names}")

    @property
    def reads_phase(self) -> bool:
        return any(branch.mixer.reads_phase for branch in self.branches)

    @property
    def shares_prediction_index(self) -> bool:
        return any(branch.mixer.shares_prediction_index for branch in self.branches)

    @property
    def reads_depth(self) -> bool:
        return any(branch.mixer.reads_depth for branch in self.branches)

    @property
    def reads_pass_kv(self) -> bool:
        return any(branch.mixer.reads_pass_kv for branch in self.branches)

    @property
    def shares_pass_selection(self) -> bool:
        return any(branch.mixer.shares_pass_selection for branch in self.branches)

    def pass_selection_names(self, name: str) -> tuple[str, ...]:
        """Each branch's selections under the layer's `name` (`_branch_names`): two QSA branches publish
        their first pass's apart, and each later pass reads its own."""
        return self._branch_names(name, lambda mixer, held: mixer.pass_selection_names(held))

    def pass_kv_names(self, name: str) -> tuple[str, ...]:
        """Each branch's keys under the layer's `name` (`_branch_names`): two attention branches publish
        their first pass's apart, and each later pass reads its own."""
        return self._branch_names(name, lambda mixer, held: mixer.pass_kv_names(held))

    def placed(self, placement: str) -> ParallelMixer:
        return dataclasses.replace(self, branches=tuple(dataclasses.replace(branch, mixer=branch.mixer.placed(
            placement)) for branch in self.branches))

    def _branch_names(self, name: str, names: Callable[[MixerBase, str], tuple[str, ...]]) -> tuple[str, ...]:
        """What each branch's mixer publishes for a loop's later passes (`names` of it and a name), under
        the layer's `name` with its own beneath it by its branch's name (`branched`)."""
        return tuple(held for branch in self.branches
                     for held in names(branch.mixer, branched(name, branch.name)))

    @property
    def keeps_triton_gemm(self) -> bool:
        return any(branch.mixer.keeps_triton_gemm for branch in self.branches)

    @property
    def works_by_slot(self) -> bool:
        return any(branch.mixer.works_by_slot for branch in self.branches)

    def lane_states(self, ctx: MixerContext, dtype: jnp.dtype) -> frozenset[str] | None:
        return joined_lane_states(((branch.mixer, ctx) for branch in self.branches), dtype)

    @property
    def draws_init_std(self) -> bool:
        return all(branch.mixer.draws_init_std for branch in self.branches)

    @property
    def drops_attention(self) -> bool:
        return all(branch.mixer.drops_attention for branch in self.branches)

    def publications(self, kv_shared: bool) -> tuple[frozenset[str], frozenset[str]]:
        """`MixerBase.publications` of its branches in the order they run, each reading the store after the
        branches before it: a key one reads is the layer's own read where no branch before it wrote it."""
        reads: set[str] = set()
        writes: set[str] = set()
        for branch in self.branches:
            read, written = branch.mixer.publications(kv_shared)
            reads |= read - writes
            writes |= written
        return frozenset(reads), frozenset(writes)

    @property
    def indexed_mixers(self) -> tuple[IndexedMixer, ...]:
        return tuple(indexed for branch in self.branches for indexed in branch.mixer.indexed_mixers)

    @property
    def keeps_cache(self) -> bool:
        return any(branch.mixer.keeps_cache for branch in self.branches)

    @property
    def reads_blocks(self) -> bool:
        return any(branch.mixer.reads_blocks for branch in self.branches)

    def marks(self) -> tuple[str, ...] | None:
        """The names any branch marks; every name where one marks every name."""
        marked = [branch.mixer.marks() for branch in self.branches]
        if any(names is None for names in marked):
            return None
        return tuple(dict.fromkeys(name for names in marked if names is not None for name in names))

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        return next((f"branch {branch.name!r}: {refusal}" for branch in self.branches
                     if (refusal := branch.mixer.mixed_refusal(ctx)) is not None), None)

    def packed_cache_refusal(self) -> str | None:
        return self._branch_refusal(lambda mixer: mixer.packed_cache_refusal())

    def fork_refusal(self) -> str | None:
        return self._branch_refusal(lambda mixer: mixer.fork_refusal())

    def fork_sharing_refusal(self, linear: bool) -> str | None:
        return self._branch_refusal(lambda mixer: mixer.fork_sharing_refusal(linear))

    def _branch_refusal(self, refusal_of) -> str | None:
        """The first branch's refusal `refusal_of(mixer)` says, named by its branch, or None."""
        return next((f"branch {branch.name!r}: {refusal}" for branch in self.branches
                     if (refusal := refusal_of(branch.mixer)) is not None), None)

    def generation_refusal(self) -> str | None:
        return next((refusal for branch in self.branches
                     if (refusal := branch.mixer.generation_refusal()) is not None), None)

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        factories = tuple((branch.name, branch.mixer.build(_branch_context(ctx, branch)),
                           float(branch.input_multiplier), float(branch.output_multiplier),
                           branch.mixer.reads_phase)
                          for branch in self.branches)
        referenced = any(isinstance(factory(parent=None), ReadsReference) for _, factory, *_ in factories)
        layer = ReferencedParallelMixers if referenced else ParallelMixers
        return functools.partial(layer, branches=factories)


def branched(name: str, branch: str) -> str:
    """A publication `name` of a parallel layer's as its `branch` holds it (`ParallelMixer.pass_kv_names`)."""
    return f"{name}/{branch}"


def _branch_context(ctx: MixerContext, branch: ParallelBranch) -> MixerContext:
    """The layer's context `ctx` as `branch` builds over it: a loop's first pass's keys and selection its
    own (`branched`) where it reads them, none where it reads none."""
    keys, selects = branch.mixer.reads_pass_kv, branch.mixer.shares_pass_selection
    return dataclasses.replace(
        ctx, pass_kv=branched(ctx.pass_kv, branch.name) if keys and ctx.pass_kv is not None else None,
        pass_kv_window=ctx.pass_kv_window if keys else None,
        pass_selection=(branched(ctx.pass_selection, branch.name)
                        if selects and ctx.pass_selection is not None else None))

