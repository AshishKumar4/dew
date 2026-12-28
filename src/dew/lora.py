"""Low-rank adapters (LoRA) for Dew models.

LoRA is from arXiv 2106.09685. Next to a target kernel `W` of shape
`[in..., out...]`, the tree holds `lora_A` of shape `[in..., r]` and `lora_B` of
shape `[r, out...]`, and the module computes `x W + scale * (x A) B` with
`scale = alpha / r` (`alpha / sqrt(r)` for rsLoRA, arXiv 2312.03732). Merging
adds `scale * A B` into the kernel and removes the factors. A target is its
module's path in the tree, such as `("params", "layers_0", "self_attn", "q_proj")`,
so one description works for every model.

`LoRA` is the adapter spec a user writes and a run records, with PEFT's own
fields. `LoRA.apply` attaches it to a model and its variables, and `LoRA.load`
reads one from disk. Both return an `Adapter`, which holds the adapted model;
the variables, with the factors under `params` and every base weight under
`FROZEN`, so any objective trains only the factors; and the bindings that
`merge` and `save` use. The adapted model wraps `apply` and `init` in a Flax
method interceptor instead of swapping modules, and adds `FROZEN` back into
`params` itself. It also handles what PEFT's wrapper layers do: the factor
shapes of a `DenseGeneral` with several contracted axes, the kernel path's
compute dtype, dropout on the branch input, and the parameter names that the
merge and the export agree on.

The file formats are the references' own. PEFT's directory
(`adapter_config.json`, `adapter_model.safetensors`, keys
`base_model.model.<module>.lora_A.weight`) is what Transformers loads. The
Diffusers file (`pytorch_lora_weights.safetensors`, keys
`<component>.<module>.lora_A.weight`, with each component's PEFT config in the
header's `lora_adapter_metadata`) is what a pipeline's `load_lora_weights`
reads. Kohya/sgm keys are not accepted. Module names resolve to tree paths
through a loaded source's `Pretrained.layouts`; a model built from the registry
passes none, and `bound_layouts` reads the names and shapes from its own
kernels.
"""
from __future__ import annotations

import contextvars
import dataclasses
import functools
import json
import math
import numbers
import re
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path as FilePath
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, traverse_util
from flax.core import meta
from flax.linen.dtypes import canonicalize_dtype, promote_dtype
from flax.linen.module import Interceptor
from flax.nnx import bridge

from dew._cache import INTERCEPTED, outside_pricing
from dew._records import ADDED, JSON, finite, scoped
from dew.batch import (
    FROZEN,
    Path,
    Variables,
    freeze,
    leaves_by_path,
    merge as overlay,
    part,
    select,
    thaw,
    unboxed,
)
from dew.distributed.host import frozen_as_stored
from dew.interop.safetensors_io import read_file, write_file
from dew.interop.streaming import WeightLayout
from dew.nn import inspection
from dew.nn.backbones.layer_names import (
    DEPTHS,
    LAYERS,
    Deferred,
    RunCut,
    built_or_deferred,
    cut_runs,
    stacked_by_stage,
    stage_count,
    stored_layers,
)
from dew.nn.dense import _contractions, _linear_site, _plain_dense
from dew.nn.dropout import Dropout, adapter_dropping
from dew.nn.expert_adapters import (
    FACTOR_DTYPE,
    INIT_A,
    INIT_A_EXPERTS,
    INIT_B,
    KEPT_EXPERTS,
    declared_factors,
    declared_slices,
    expert_matrix,
    rank_padded,
    variant_factors,
    variant_slices,
    with_experts,
)
from dew.nn.expert_low_rank import LowRank, LowRankSite
from dew.nn.expert_parameters import expert_kernel
from dew.nn.expert_routes import Groups, Variants
from dew.nn.flops import (
    MissingFlopsCount,
    counted_flops,
    frozen_training_flops,
    parameter_flops,
    projection_flops,
)
from dew.nn.host_memory import fetched
from dew.nn.kept_slices import ExpertBank, Kept, StackedLeaf, with_slices
from dew.nn.kernels import low_rank, selection
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.projections import recipe_takes
from dew.nn.precision import accumulated, at_least_fp32, biased, exact_float32, float32_dot_general
from dew.nn.projections import model_tree, split_held_groups, targeted_groups, unpacked
from dew.nn.protocols import (
    Adapted,
    Counted,
    CountedConditionedSpatial,
    CountedImages,
    CountedLogits,
    CountedLogitsTraining,
    CountedMatrixUsage,
    CountedMultimodal,
    CountedParameters,
    CountedPredictionParameters,
    CountedPredictions,
    CountedPredictionTraining,
    CountedSelectedLogits,
    CountedSelectedLogitsTraining,
    CountedSequences,
    CountedSpatial,
    CountedTraining,
    CountedVideo,
    ProjectionGroup,
    StagedStacks,
)
from dew.nn.sharding import (
    LOW_RANK_FACTORS,
    declared,
    factor_axes,
    launched_whole,
    scanned_layers,
    stored_paths,
)
from dew.quantization import (
    FROZEN_FP8,
    QUANTIZATION,
    InputQuantization,
    decoded_frozen_fp8,
    matrix_geometry,
    measured_fp8_sites,
)
from dew.registry import Wrapper, rebuilt, wrapper_layers

PEFT_CONFIG = "adapter_config.json"
PEFT_WEIGHTS = "adapter_model.safetensors"
PEFT_PREFIX = "base_model.model."
DIFFUSERS_WEIGHTS = "pytorch_lora_weights.safetensors"
DIFFUSERS_METADATA = "lora_adapter_metadata"

FACTORS = LOW_RANK_FACTORS



def stored_name(module: str, factor: str) -> str:
    """A factor's (`FACTORS`) stored tensor name under its module's: `<module>.<factor>.weight`, PEFT's
    and Diffusers' `lora_A.weight` and `lora_B.weight`."""
    return f"{module}.{factor}.weight"


def stored_factor(name: str) -> tuple[str, str] | None:
    """The module and the factor (`FACTORS`) a stored tensor name holds (`stored_name`), None where it
    holds no factor."""
    for factor in FACTORS:
        suffix = stored_name("", factor)
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[:-len(suffix)], factor
    return None


@dataclass(frozen=True)
class Target:
    """One adapted kernel's rank and alpha, and of an expert bank the `experts` it adapts, of the bank's,
    where they are some alone (None every one): its factors hold those experts', so no other's train."""

    rank: int
    alpha: float
    experts: Groups | None = dataclasses.field(default=None, metadata={ADDED: True})


def _rank(owner: str, rank: object) -> int:
    """`rank`, refused unless a positive int. This and `_alpha` and `_dropout`
    hold the numbers every description of an adapter states (a `LoRA`, an
    `AdapterRecord`, a PEFT or Diffusers file's config) to one rule."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"{owner}: rank must be a positive integer, not {rank!r}")
    return rank


def _dropout(owner: str, dropout: object) -> float:
    """`dropout` as a float, refused outside [0, 1)."""
    if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= float(dropout) < 1:
        raise ValueError(f"{owner}: dropout must be in [0, 1), not {dropout!r}")
    return float(dropout)


@dataclass(frozen=True)
class LoRA:
    """A low-rank adapter spec with PEFT's own fields.

    A user writes it and a run records it (`RunConfig.lora`,
    `--lora.rank 16 --lora.modules q_proj v_proj`).

    `modules` are PEFT's `target_modules`. A projection matches when its name
    relative to the model (`model.layers.0.self_attn.q_proj`, or `to_q` under a
    pipeline component) equals an entry or ends in `.` followed by the entry.
    `alpha` None means twice the rank. `rslora` scales by `alpha / sqrt(rank)`, and
    `dropout` drops the branch's input in a training forward pass. `rank` must be a
    positive int, `modules` must name at least one projection, and `dropout` must be
    in [0, 1).

    `source` starts the adapter from an imported one's factors instead of a fresh
    draw (`--lora.source`): a PEFT adapter directory or a Diffusers file, local or
    a Hub repo as `repo` or `repo@revision`, which a run records as `repo@commit`
    (`resolved`). `weight_name` names its file, or a folder of PEFT's files, as
    Diffusers' does (`--lora.weight-name`); without it a source's PEFT files, its
    Diffusers file or its one root `.safetensors` file is read. The spec states what
    the file holds, and an adapter whose ranks, alpha, targets, rslora, dropout or
    trained modules differ from it is refused.

    `trained` are PEFT's `modules_to_save` (`--lora.trained lm_head loop_bridge`):
    modules of the base the adapter trains whole beside its factors, matched as
    `modules` are, a looped decoder's own (`loop_bridge`, `loop_reads`) as any
    other; their weights train, merge and save with the factors, as PEFT writes them
    (`<module>.weight` beside the factors, `modules_to_save` in the config).
    """

    rank: int
    modules: tuple[str, ...]
    alpha: float | None = None
    rslora: bool = False
    dropout: float = 0.0
    source: str | None = None
    weight_name: str | None = None
    trained: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.modules, str):
            raise ValueError("modules is a sequence of module names, not one string")
        object.__setattr__(self, "modules", tuple(self.modules))
        _rank("LoRA", self.rank)
        if self.alpha is not None:
            finite(self.alpha, "LoRA: alpha")
        if self.weight_name is not None and self.source is None:
            raise ValueError("LoRA: weight_name names a file of the imported adapter `source`, which is "
                             "unset")
        _dropout("LoRA", self.dropout)
        if not self.modules or any(not isinstance(module, str) or not module for module in self.modules):
            raise ValueError("modules names at least one projection")
        if isinstance(self.trained, str) or any(not isinstance(module, str) or not module
                                                for module in self.trained):
            raise ValueError("trained is a sequence of module names, not one string")
        object.__setattr__(self, "trained", tuple(self.trained))

    def apply(self, model: nn.Module, variables: Variables, *, key: int | jax.Array,
              layouts: Mapping[str, WeightLayout] | None = None,
              fp8_base: InputQuantization | None = None,
              base: AdapterBase | None = None) -> Adapter:
        """Attach this adapter to `model` over `variables` and draw its factors, or read them from
        `source`, refused unless they are the adapter this spec states.

        `layouts` maps module names to tree paths: `Pretrained.layouts` for a loaded
        source, or None for a model built from its class, whose own module paths are
        its names. `base` is the published model `model` was loaded from
        (`Pretrained.adapt` passes it), which each component's PEFT config names. An
        entry of `modules` that matches no projection is refused. A is drawn per
        module from `key` in sorted name order, the way PEFT draws it, and B is
        zero, so the adapted model computes exactly what the source does.

        `fp8_base` (`fp8_base`'s measurement) runs its frozen sites' products in
        FP8: their kernels are packed from the base this adapter freezes, and the
        model computes them under the record, inside the adapter's branch. FP8
        changes the function, by about E4M3's rounding of each operand. Until an
        FP8 product keeps fp32's sums (ledger 1625) it saves neither memory nor
        time: its codes take two bytes a parameter, as bf16's do, and multiply as
        bf16 values (`dew.quantization.frozen_fp8_product`).
        """
        from dew.nn.inputs import request_key

        _refuse_unadaptable(model)
        # A draw boxes the parameters its modules declare the axes of. The adapter holds the store as the
        # caller does and binds each layer's own projection off its shapes (`layer_shapes`); an FP8 base
        # packs its sites' codes from each layer's own kernels (`_fp8_packed`).
        # A group packed over members trained apart splits, so the adapter's split keeps each as it was.
        variables = unpacked(model, unboxed(variables), mixed=True)
        if fp8_base is not None:
            variables = model_tree(model, variables)
            model = fp8_base.joined(model)
        scaling = 2.0 * self.rank if self.alpha is None else float(self.alpha)
        if self.source is not None:
            return self._imported(self.source, model, variables, layouts, scaling, base)
        source, variables = variables, layer_shapes(model, variables)
        bound = _named(bound_layouts(model, variables, layouts or {}), self.modules)
        targets: dict[Path, Target] = {}
        leaves: dict = {}
        experts = _bound_experts(bound, variables)
        # Split in source-name order, including aliases of expert banks.
        keys = None if _shaped(source) else jax.random.split(request_key(key), len(bound))
        for position, name in enumerate(sorted(bound)):
            held = experts.get(bound[name].paths[0][:-1])
            factors = _factors(name, bound[name], variables, self.rank, held)
            if factors.module in targets:
                # Another expert's name of a bank whose factor pair one draw makes, at its first name's key.
                continue
            targets[factors.module] = Target(self.rank, scaling, held)
            if keys is None:
                factors.declare(leaves, self.rank)
            else:
                a, b = factors.shapes(self.rank)
                init = INIT_A_EXPERTS if factors.experts else INIT_A
                _insert_factors(leaves, factors.module, init(keys[position], a, FACTOR_DTYPE),
                                INIT_B(keys[position], b, FACTOR_DTYPE))
        bases = {} if base is None else dict.fromkeys(_components(bound) or {""}, base)
        trained = _trained(layouts or _own_layouts(variables), self.trained, variables)
        return Adapter.bound(model, overlay(source, leaves), targets, self.rslora, self.dropout, bound,
                             bases, trained, self.trained)

    def _imported(self, source: str, model: nn.Module, variables: Variables,
                  layouts: Mapping[str, WeightLayout] | None, scaling: float,
                  base: AdapterBase | None) -> Adapter:
        """The adapter `source` holds over `variables` (`load`), bound to `base` where the bundle names
        one, refused unless it binds the projections `modules` selects at this spec's rank, alpha,
        rslora and dropout."""
        # The commit the run records (`resolved`), so what it loads is what it names.
        from dew.interop.sources import pinned_source

        adapter = LoRA.load(model, variables, _adapter_files(pinned_source(source), self.weight_name),
                            layouts=layouts, base=base)
        shapes = layer_shapes(model, variables)
        wanted = set(_named(bound_layouts(model, shapes, layouts or {}), self.modules))
        stated = {"targets": sorted(wanted), "rank": self.rank, "alpha": scaling, "rslora": self.rslora,
                  "dropout": self.dropout,
                  "trained": sorted(_trained(layouts or _own_layouts(shapes), self.trained, shapes))}
        targets = adapter.targets.values()
        held = {"targets": sorted(adapter.layouts), "rank": {target.rank for target in targets},
                "alpha": {target.alpha for target in targets}, "rslora": adapter.rslora,
                "dropout": adapter.dropout, "trained": sorted(adapter.trained)}
        # Each target states its own rank and alpha: the spec's are every target's.
        differ = [name for name in stated
                  if held[name] != ({stated[name]} if name in ("rank", "alpha") else stated[name])]
        if differ:
            raise ValueError(f"{source} holds another adapter than this spec states: its "
                             + ", ".join(f"{name} {held[name]!r}, not {stated[name]!r}" for name in differ))
        return adapter

    def resolved(self) -> LoRA:
        """This spec with a Hub `source` at the commit its revision resolves to now
        (`SourceReference.pinned`; offline the commit the cache holds), as a run records it; a local
        source, or none, as it is."""
        from dew.interop.sources import pinned_source

        return self if self.source is None else dataclasses.replace(self, source=pinned_source(self.source))

    def fp8_base(self, model: nn.Module, variables: Variables, *, tokens: int,
                 modules: Sequence[str] | None = None,
                 layouts: Mapping[str, WeightLayout] | None = None) -> InputQuantization:
        """Measure which projections of the base this adapter freezes run
        faster in FP8 at `tokens` rows a step, on process 0's GPU for the
        whole pool, and return the record `apply` takes as its `fp8_base`
        (`measured_fp8_sites`): the sites whose FP8 product, Dew's own FP8
        GEMM on Hopper's and Blackwell's tensor cores (`quantization._fp8_rows`),
        measures faster than bf16's there (ledger 1625, row 3620).

        `modules` names the projections as `modules` does (this adapter's own
        when None) and `layouts` resolves them as `apply` does. The
        measurement holds the GPU; a run records its result, so a rerun
        reproduces the choice without measuring.
        """
        layered = thaw(model_tree(model, variables))
        bound = _named(bound_layouts(model, layered, layouts or {}),
                       self.modules if modules is None else tuple(modules))
        sites = tuple("/".join(layout.paths[0][1:-1]) for layout in bound.values())
        return measured_fp8_sites(layered, sites, tokens)

    @staticmethod
    def load(model: nn.Module, variables: Variables, path: str | FilePath, *,
             layouts: Mapping[str, WeightLayout] | None = None, base: AdapterBase | None = None) -> Adapter:
        """Return the adapter a PEFT directory or Diffusers file holds, attached to `model`.

        The adapter goes over `variables` with its factors in place. `path` is a PEFT
        adapter directory or a Diffusers file (or the directory that holds one), and
        `layouts` is read as in `apply`. Targets the model does not have, tensors
        whose shapes do not fit the bound weight, ranks that disagree with the config,
        and PEFT features this loader does not support are refused by name. `base` names the
        published model the adapter now binds to, in place of the base each config names, as
        `apply`'s does.
        """
        _refuse_unadaptable(model)
        # Held as the caller holds it, but a group packed over members trained apart, which splits so the
        # adapter's split keeps each as it was; each layer's projection bound off its shapes (`layer_shapes`).
        variables = unpacked(model, variables, mixed=True)
        shapes = layer_shapes(model, variables)
        bound = bound_layouts(model, shapes, layouts or {})
        sources = layouts or _own_layouts(shapes)
        path = FilePath(path)
        if (path / PEFT_WEIGHTS).is_file():
            where = str(path / PEFT_CONFIG)
            config = _Config.read(json.loads(FilePath(where).read_text()), where)
            tensors, _ = read_file(path / PEFT_WEIGHTS)
            return _place(model, bound, variables, shapes,
                          _entries(_components(sources), tensors, {"": config}, PEFT_PREFIX), base, sources)
        file = path if path.is_file() else path / DIFFUSERS_WEIGHTS
        if not file.is_file():
            raise FileNotFoundError(f"{path} holds neither {PEFT_WEIGHTS} nor {DIFFUSERS_WEIGHTS}")
        tensors, metadata = read_file(file)
        configs = _diffusers_configs(tensors, metadata.get(DIFFUSERS_METADATA), str(file))
        return _place(model, bound, variables, shapes, _entries(_components(sources), tensors, configs, ""),
                      base, sources)


def _adapter_selection(listed: Collection[str], weight_name: str | None) -> tuple[str, tuple[str, ...]]:
    """What `LoRA.load` reads of an adapter whose files are `listed` (relative names): the path it
    loads and the files it reads there. Inside `weight_name` where given (a Diffusers file, or a folder
    of PEFT's files), else at the root: PEFT's pair, Diffusers' file, or the one `.safetensors` file.
    Several such files with none named are refused."""
    folder = "" if weight_name is None or weight_name in listed else weight_name.strip("/")
    if weight_name is not None and not folder:
        return weight_name, (weight_name,)
    prefix = f"{folder}/" if folder else ""
    here = {name.removeprefix(prefix) for name in listed if name.startswith(prefix)}
    if PEFT_WEIGHTS in here and PEFT_CONFIG in here:
        return folder, (prefix + PEFT_CONFIG, prefix + PEFT_WEIGHTS)
    single = [DIFFUSERS_WEIGHTS] if DIFFUSERS_WEIGHTS in here else sorted(
        name for name in here if "/" not in name and name.endswith(".safetensors"))
    if len(single) != 1:
        where = folder or "its root"
        raise FileNotFoundError(f"the adapter holds no file Dew takes for it ({PEFT_WEIGHTS} with its "
                                f"config, {DIFFUSERS_WEIGHTS} or one .safetensors file) at {where}: "
                                f"{single}; name the file with --lora.weight-name")
    return prefix + single[0], (prefix + single[0],)


def _adapter_files(source: str, weight_name: str | None) -> FilePath:
    """The path `LoRA.load` reads of `source`, a local directory or file or a Hub repo at its pinned
    commit, chosen alike from either's files (`_adapter_selection`); a Hub repo's selected files alone
    are fetched."""
    local = FilePath(source)
    if local.exists():
        # The folder itself is listed, through a link to it too.
        folder = local if weight_name is None else local / weight_name
        if folder.is_file():
            return folder
        held = [path.name for path in folder.iterdir() if path.is_file()]
        return folder / _adapter_selection(held, None)[0]
    from dew.interop.sources import SourceReference, repo_files

    # The commit's own files alone are read: a cache holding the adapter's and none of the repo's other
    # files serves it offline.
    reference = SourceReference.parse(source).pinned()
    root = reference.cached()
    loaded, read = _adapter_selection(repo_files(reference.name, root), weight_name)
    for name in read:
        reference.file(root, name)
    return root / loaded


@dataclass(frozen=True)
class AdapterBase:
    """The published model an adapter was bound to: its Hub id and the commit the Hub resolved it
    to. PEFT's config names them (`base_model_name_or_path`, `revision`), so a reader on any machine
    loads the adapter onto the same weights. A config another tool wrote may name a base without a
    commit, which is read and written back as it is. An adapter holds one for each component a
    config names, since a pipeline file's components each name their own (`Adapter.bases`), and a
    run's record holds them (`AdapterRecord`), as it holds each target's binding."""

    name: str
    revision: str | None


@dataclass(frozen=True, eq=False)
class Adapter:
    """A low-rank adapter bound to one model, as `LoRA.apply` and `LoRA.load` return it.

    Two adapters compare equal only if they are the same object; compare their
    `targets` and `layouts` to compare what they bind.

    `model` computes the adapter branch in every target module and adds `FROZEN`
    back into `params` itself, so any objective can apply it to the split tree.
    `variables` holds the factors under `params` and every base weight under
    `FROZEN`, so the optimizer updates only the factors. `targets` lists the
    adapted modules' paths with their rank and alpha. `layouts` holds the
    bindings, keyed by the name a file stores each module under, that `save`
    writes the factors back through.
    """

    model: nn.Module
    variables: Variables

    @property
    def _binding(self) -> _Bound:
        """The settings `model` was adapted with (`_Bound`), the one record its branch computes from and
        `merge` and `save` read."""
        adapted = type(self.model)
        if not isinstance(adapted, Adapted):
            raise TypeError(f"{adapted.__name__} is not adapted, so it carries no adapter")
        return adapted._dew_lora_bound

    @property
    def targets(self) -> Mapping[Path, Target]:
        return self._binding.targets

    @property
    def rslora(self) -> bool:
        return self._binding.rslora

    @property
    def dropout(self) -> float:
        return self._binding.dropout

    @property
    def layouts(self) -> Mapping[str, WeightLayout]:
        return self._binding.layouts

    @property
    def bases(self) -> Mapping[str, AdapterBase]:
        return self._binding.bases

    @property
    def trained(self) -> Mapping[str, WeightLayout]:
        """The base's tensors the adapter trains whole (`LoRA.trained`), by the name a file stores each
        under."""
        return self._binding.trained

    @classmethod
    def bound(cls, model: nn.Module, variables: Variables, targets: Mapping[Path, Target], rslora: bool,
              dropout: float, layouts: Mapping[str, WeightLayout],
              bases: Mapping[str, AdapterBase] | None = None,
              trained: Mapping[str, WeightLayout] | None = None, saved: Sequence[str] = ()) -> Adapter:
        """Adapt `model` to `targets` and split `variables` into factors and frozen weights.

        The factors go under `params` and everything else under `FROZEN`,
        but what a split tree already trains keeps training (`freeze`), as do
        a cross-attention block's leaves (`crossing`), which a source attached
        unsplit holds beside its weights (`Pretrained.with_cross_attention`),
        and the leaves of the tensors it trains whole (`trained`, by the entries
        `saved` that select them, `LoRA.trained`). `bases` are the published
        models its components were bound to (`Adapter.bases`).
        """
        from dew.nn.cross_attention import crossing

        bound = _Bound(targets, rslora, dropout, layouts, dict(bases or {}), trained=dict(trained or {}),
                       saved=tuple(saved))
        variables = bound.sliced(_holding(model, variables, bound.kept | frozenset(bound.slices)))
        split = frozen_as_stored(variables, lambda path: bound.trains(path) or crossing(path))
        return cls(_adapted(model, bound), _fp8_packed(model, split))

    @classmethod
    def from_run(cls, directory: str | FilePath, *, step: int | str | None = None,
                 ema: bool | None = None, trust: Sequence[str] = ()) -> Adapter:
        """Return the adapter a run trained, rebuilt from the run's own record and checkpoint.

        It holds the adapted model, the checkpoint's variables and the bindings the
        run recorded, so `save` writes the factors under the source's names without
        the source at hand: the recorded model's own part of a tree that nests it
        beside others (`Objective._recorded_part`, a decision's backbone). A recorded
        binding whose shapes do not fit the restored factors is refused by name.
        `trust` is as `TextGeneration.from_run` takes it.
        """
        from dew.inference.tasks import SavedRun, saved_model

        # Its weights and model record alone, which no path of the source's release holds (`selected`).
        run = SavedRun.selected(str(directory), step, trust)
        config = saved_model(run.record, None)
        adapter = recorded_adapter(config.wrappers)
        if adapter is None:
            raise ValueError(f"{directory} trained no adapter")
        variables = run.variables(ema=ema)
        # The recorded model's own tree, where the objective's nests it beside parts the record leaves out.
        if run.objective._recorded_part is not None:
            variables = part(variables, run.objective._recorded_part)
        return cls.recorded(config.build(), variables, adapter)

    @classmethod
    def recorded(cls, model: nn.Module, variables: Variables, adapter: AdapterRecord) -> Adapter:
        """Return the adapter a model record's `adapter` describes.

        It goes over the adapted `model` and a checkpoint's `variables`. The model holds the adapter's
        settings (`_Bound`), so a record that describes other settings than the ones it was adapted
        with is refused rather than read past.
        """
        adapted = type(model)
        if not isinstance(adapted, Adapted):
            raise ValueError(f"{adapted.__name__} is not adapted, so it carries no adapter")
        if _record(adapted._dew_lora_bound) != adapter:
            raise ValueError(f"the record's adapter is not the one {adapted.__name__} was adapted with")
        targets, layouts = adapter.bound()
        # The checkpoint's layers as its model's own tree holds them, read off its shapes (`layer_shapes`):
        # each target's kernel and factors at its layer's path, wherever the store keeps them.
        whole = layer_shapes(unadapted(model), variables, banks=True)
        for name, layout in layouts.items():
            module = layout.paths[0][:-1]
            rank = targets[module].rank
            try:
                expected = _factors(name, layout, whole, rank, targets[module].experts).shapes(rank)
            except (KeyError, ValueError) as error:
                raise ValueError(f"the recorded binding {name} does not fit the checkpoint: "
                                 f"{error}") from None
            node = _node(whole, module)
            found = tuple(tuple(np.shape(node[factor])) for factor in FACTORS)
            if found != expected:
                raise ValueError(f"the recorded binding {name} expects factors {expected}, and the "
                                 f"checkpoint holds {found}")
        for name, layout in adapter.trained_layouts().items():
            missing = [path for path in layout.paths if not _holds(whole, path)]
            if missing:
                raise ValueError(f"the recorded trained tensor {name} reads {missing}, which the checkpoint "
                                 "does not hold")
        return cls(model, variables)

    def scale(self, target: Target) -> float:
        return _scale(target, self.rslora)

    def merge(self, variables: Variables) -> Variables:
        """Merge each delta into its kernel and remove the factors. The sum uses at least fp32 and
        is stored in the kernel's dtype. Frozen FP8 kernels are decoded, their codes removed."""
        merged, packed = self._merged_weights(variables)
        if packed:
            raise ValueError(f"{'/'.join(next(iter(packed)))} is packed (codes served as they are, "
                             "`packed_weights`), which a merge would rewrite: serve the adapter beside them, "
                             "or load the source without packed_weights to merge it")
        return merged

    def _merged_weights(self, variables: Variables):
        """The effective tree and any low-rank terms that must stay beside a packed product."""
        variables = self._binding.composed(decoded_frozen_fp8(thaw(model_tree(
            unadapted(self.model), variables, planned_from=_bare(variables)))))
        merged, packed = {}, {}
        for path, target in self.targets.items():
            node = _node(variables, path)
            factors = node["lora_A"], node["lora_B"], self.scale(target)
            if matrix_geometry(variables, path).held == "packed":
                packed[path] = factors
            else:
                _insert(merged, (*path, "kernel"), _merged(node["kernel"], *factors, target.experts))
        dropped = {(*path, factor) for path in self.targets for factor in FACTORS}
        return select(overlay(variables, merged), lambda path: path not in dropped), packed

    def save(self, variables: Variables, path: str | FilePath) -> None:
        """Write the adapter's factors from `variables` under its own module names.

        The names are the ones this adapter bound, so a run saves what it trained from
        the tree it trained, split or whole. With a single unnamed component (a
        decoder source, or a model built from its class), it writes PEFT's directory.
        A pipeline source, whose weights are named under several components, gets the
        Diffusers file with each component's PEFT config in its header.
        """
        from dew.interop.drawn import export_rows

        # Its factors by their layers' names, a banked store's rows and a stage-stacked one's read home as
        # they are written (the base's never), each factor sized by its layer's projection's shape
        # (`layer_shapes`).
        base = unadapted(self.model)
        # A table trained whole (`trained`) at its own rows, where a live state holds it padded.
        variables = export_rows(base, variables, hosted_only=True)
        shapes = layer_shapes(base, variables, banks=True)
        variables = thaw(stored_layers(base, variables, banks=True, lazily=True,
                                       planned_from=_bare(variables)))
        components = _components({**self.layouts, **self.trained})
        unbound = set(self.targets) - {layout.paths[0][:-1] for layout in self.layouts.values()}
        if unbound:
            raise ValueError(f"{', '.join('/'.join(module) for module in sorted(unbound))} is not a "
                             "projection this adapter bound")
        # A run recorded before a target held its experts trained a bank's every one, whatever it bound.
        lost = sorted("/".join(module) for module, held in _bound_experts(self.layouts, shapes).items()
                      if held is not None and self.targets[module].experts is None)
        if lost:
            raise ValueError(f"{', '.join(lost)} trained factors of every expert of a bank, of which this "
                             "adapter names some alone, and a file holds no other's: `merge` keeps them all")
        tensors: dict[str, np.ndarray] = {}
        named: dict[str, dict[str, Target]] = {}
        # Each bound name's factors: a bank written an expert apart, each expert's under its own.
        for name, layout in self.layouts.items():
            target = self.targets[layout.paths[0][:-1]]
            component, relative = _component(components, name)
            factors = _factors(name, layout, shapes, target.rank, target.experts)
            for factor in (factors.a, factors.b):
                tensors[factor.name] = factor.export(variables)
            named.setdefault(component, {})[relative] = target
        # Each tensor trained whole under its own name, its module among its component's saved ones.
        saved: dict[str, set[str]] = {}
        for name, layout in self.trained.items():
            component, relative = _component(components, name)
            tensors[name] = self._binding.exported(layout, variables)
            entries = self._binding.saved
            saved.setdefault(component, set()).update(_saved_by(entries, relative) if entries
                                                       else {_saved_module(relative) or relative})
        path = FilePath(path)
        path.mkdir(parents=True, exist_ok=True)
        configs = {component: _config(self, named.get(component, {}), self.bases.get(component),
                                      saved.get(component, ()))
                   for component in sorted({*named, *saved})}
        if not components:
            (path / PEFT_CONFIG).write_text(json.dumps(configs[""], indent=2) + "\n")
            write_file({PEFT_PREFIX + name: tensor for name, tensor in tensors.items()},
                       path / PEFT_WEIGHTS, {"format": "pt"})
            return
        metadata = {f"{component}.{field}": value
                    for component, config in configs.items() for field, value in config.items()}
        write_file(tensors, path / DIFFUSERS_WEIGHTS,
                   {"format": "pt", DIFFUSERS_METADATA: json.dumps(metadata, indent=2, sort_keys=True)})


@dataclass(frozen=True, eq=False)
class AdapterSet:
    """Several adapters of one model, served over its one copy of the base weights by name: each row of a
    call runs under its own adapter, which the call names (`apply(..., adapters=rows)`, `rows` `[B]` int32
    holding each row's place in `names`, -1 for the base model alone), as vLLM and S-LoRA serve many
    adapters over one base and one cache, and a request names its adapter (`dew.inference.Server.submit`).

    Each target's factors stack along an adapter axis, before the factor's own axes, each adapter's rank
    zero-padded to the largest, which adds exact zeros, and its scale held apart (`_Bound.scales`); an
    adapter that leaves a target be holds zero factors and a zero scale there. Over an expert bank each
    routed token's row reads its own adapter's factors of its expert, and the experts an adapter trains
    whole take its own rows alone (`dew.nn.expert_adapters`). `model` is the base adapted
    to every adapter's targets at once, and `variables` holds the base weights under `FROZEN` and the
    stacked factors under `params`. A set serves; train or save each adapter on its own (`Adapter`).
    """

    model: nn.Module
    variables: Variables

    @property
    def names(self) -> tuple[str, ...]:
        """The adapters, in the order a row's index names them (the call's `adapters`)."""
        return adapter_names(self.model)

    def index(self, name: str | None) -> int:
        """The place of the adapter `name` in `names`; -1, the base model alone, for None."""
        if name is None:
            return -1
        if name not in self.names:
            raise ValueError(f"this adapter set holds no adapter named {name!r}: it holds "
                             f"{', '.join(self.names)}")
        return self.names.index(name)

    @classmethod
    def load(cls, model: nn.Module, variables: Variables,
             adapters: str | FilePath | Mapping[str, str | FilePath], *,
             layouts: Mapping[str, WeightLayout] | None = None) -> AdapterSet:
        """The set of the adapters `adapters` names over `model` and its `variables` (`LoRA.load` each):
        a mapping from each adapter's name to its PEFT directory or Diffusers file, or a directory whose
        subdirectories each hold one PEFT adapter, named as they are."""
        if not isinstance(adapters, Mapping):
            root = FilePath(adapters)
            adapters = {held.name: held for held in sorted(root.iterdir()) if (held / PEFT_WEIGHTS).is_file()}
            if not adapters:
                raise FileNotFoundError(f"{root} holds no subdirectory with a PEFT adapter ({PEFT_WEIGHTS})")
        return cls.of({name: LoRA.load(model, variables, path, layouts=layouts)
                       for name, path in adapters.items()})

    @classmethod
    def of(cls, adapters: Mapping[str, Adapter]) -> AdapterSet:
        """The set of `adapters`, each bound over the same base model and weights, by name: the set runs
        every adapter's factors over the first's other variables (its base's weights, and what an adapter
        trains beside its factors, a cross-attention block), so an adapter whose other variables differ
        from the first's, which would run over another base than its own, is refused (ledger 4494)."""
        if not adapters:
            raise ValueError("an adapter set holds an adapter or more")
        names = tuple(adapters)
        first = adapters[names[0]]
        base = unadapted(first.model)
        if any(unadapted(adapter.model) != base for adapter in adapters.values()):
            raise ValueError("an adapter set's adapters are bound over one base model")
        kept = _beside_factors(first.variables)
        for name in names[1:]:
            held = _beside_factors(adapters[name].variables)
            if held.keys() != kept.keys() or not all(_same(held[path], kept[path]) for path in kept):
                raise ValueError(f"adapter {name!r} is bound over other weights than {names[0]!r}'s, and an "
                                 f"adapter set runs every adapter over one base's")
        # Each target's kernel's shape, the base read as its adapters hold it, the one store they share.
        weights = layer_shapes(base, unboxed(thaw(first.variables)))
        factors = {name: leaves_by_path(adapter.variables["params"]) for name, adapter in adapters.items()}
        paths = sorted({path for adapter in adapters.values() for path in adapter.targets})
        stacked, scales, targets = {}, {}, {}
        for path in paths:
            held = {name: adapter.targets[path] for name, adapter in adapters.items()
                    if path in adapter.targets}
            rank, shape = (max(target.rank for target in held.values()),
                           matrix_geometry(weights, path).shape)
            experts = None
            scales[path] = tuple(_scale(held[name], adapters[name].rslora) if name in held else 0.0
                                 for name in names)
            if len(shape) == 3 and expert_kernel((*path, "kernel")):
                # A bank's, over the experts any adapter adapts, each expert's adapters together.
                every = tuple(range(shape[0]))
                own = {name: every if target.experts is None else target.experts.ids
                       for name, target in held.items()}
                union = tuple(sorted({expert for each in own.values() for expert in each}))
                experts = None if union == every else Groups(union, len(every))
                for factor in FACTORS:
                    stacked[(*path[1:], factor)] = variant_factors(
                        factor, [(factors[name][(*path[1:], factor)], own[name]) if name in held
                                 else None for name in names], union, rank)
            else:
                some = factors[next(iter(held))]
                a, b = some[(*path[1:], "lora_A")], some[(*path[1:], "lora_B")]
                # The axes before a factor's own: a scanned run's layers.
                lead = a.ndim + b.ndim - 2 - len(shape)
                for factor, axis, like in (("lora_A", a.ndim - 1, a.shape), ("lora_B", lead, b.shape)):
                    leaves = [rank_padded(factors[name].get((*path[1:], factor)) if name in held else None,
                                          axis, like, rank) for name in names]
                    stacked[(*path[1:], factor)] = jnp.stack(leaves, axis=lead)
            targets[path] = Target(rank, float(rank), experts)
        # The experts each adapter trains whole, its own rows' alone (`expert_routes.Variants`).
        routed: dict[Path, tuple[int, ...]] = {}
        slices = {name: adapter._binding.slices for name, adapter in adapters.items()}
        for path in sorted({path for held in slices.values() for path in held if expert_kernel(path)}):
            leaf = (*path[1:-1], KEPT_EXPERTS)
            routed[path], stacked[leaf] = variant_slices(
                {place: (factors[name][leaf], slices[name][path]) for place, name in enumerate(names)
                 if path in slices[name]}, len(names) + 1)
        # What the first adapter's tree trains besides these (a cross-attention block) stays.
        params = {path: leaf for path, leaf in
                  traverse_util.flatten_dict(first.variables["params"]).items()
                  if not _trained_experts(path)}
        layouts = {name: layout for adapter in adapters.values() for name, layout in adapter.layouts.items()}
        trained = {name: layout for name, layout in first.trained.items()
                   if not (layout.expert_index is not None and routed.keys() & set(layout.paths))}
        model = _adapted(base, _Bound(targets, layouts=layouts, names=names, scales=scales, routed=routed,
                                      trained=trained, saved=first._binding.saved))
        return cls(model, {**first.variables, "params": traverse_util.unflatten_dict({**params, **stacked})})


def _beside_factors(variables: Variables) -> Mapping[tuple[str, ...], object]:
    """Every leaf of `variables` but what an adapter set holds each adapter's own of, its low-rank factors
    (`FACTORS`) and the experts it trains whole (`_trained_experts`), by its collection and path, a
    trainer's split of them whole again (`thaw`), so adapters over one base split apart compare alike."""
    return {(collection, *path): leaf for collection, tree in thaw(variables).items()
            for path, leaf in leaves_by_path(tree).items()
            if path[-1] not in FACTORS and not _trained_experts(path)}


def _trained_experts(path: Path) -> bool:
    """Whether the leaf at `path` (under its collection) is an expert bank's trained experts
    (`KEPT_EXPERTS`; a table's trained parts are no bank's)."""
    return path[-1] == KEPT_EXPERTS and expert_kernel((*path[:-1], "kernel"))


def _same(leaf, other) -> bool:
    """Whether two variables' leaves are one: the same node, or nodes of one structure (a quantized kernel's
    values and scales) whose arrays are of one shape, dtype and values."""
    if leaf is other:
        return True
    (ours, structure), (theirs, held) = jax.tree.flatten(leaf), jax.tree.flatten(other)
    return structure == held and all(
        np.shape(a) == np.shape(b) and jnp.result_type(a) == jnp.result_type(b)
        and bool(jnp.array_equal(a, b)) for a, b in zip(ours, theirs, strict=True))


def adapter_names(model: nn.Module) -> tuple[str, ...]:
    """The adapters an adapter set's model serves by name (`AdapterSet.names`); none for any other model."""
    adapted = type(model)
    return adapted._dew_lora_bound.names if isinstance(adapted, Adapted) else ()


def _refuse_unadaptable(model: nn.Module) -> None:
    """Refuse a model already adapted, and an NNX model behind Flax's bridge,
    whose `nnx.Linear` makes no `Dense` call the branch could join: its
    factors would train while its forward never read them."""
    if isinstance(type(model), Adapted):
        raise ValueError("The model is already adapted")
    if isinstance(model, bridge.ToLinen):
        raise TypeError(f"{model.nnx_class.__name__} is an NNX model behind flax.nnx.bridge.ToLinen; an "
                        "adapter joins flax.linen.Dense calls, and its nnx.Linear layers make none. Adapt "
                        "it in NNX before the bridge: flax.nnx.LoRALinear in place of nnx.Linear, or "
                        "flax.nnx.LoRA beside it")


def _held_factors(module: nn.Module) -> tuple[jax.Array, jax.Array]:
    """The factors where the model holds them. Only their selected consumer moves them."""
    a, b = (meta.unbox(module.get_variable("params", name)) for name in LOW_RANK_FACTORS)
    return a, b


def _scale(target: Target, rslora: bool) -> float:
    return target.alpha / (math.sqrt(target.rank) if rslora else target.rank)


def _merged(kernel, a, b, scale: float, experts: Groups | None = None) -> jax.Array | Deferred:
    """`_updated`, of a bank's `experts` alone where its factors are theirs (`Target.experts`), or over
    leaves an export reads as it writes them (a bank's rows, `stored_layers`) the merge it builds as it
    writes it (`Deferred`)."""
    def updated(kernel, a, b) -> jax.Array:
        kernel, a, b = fetched((kernel, a, b))
        if experts is None:
            return _updated(kernel, a, b, scale)
        rows = np.asarray(experts.ids)
        return with_slices(jnp.asarray(kernel), rows, _updated(kernel[rows], a, b, scale))

    return built_or_deferred(updated, kernel, a, b)


def _updated(kernel: jax.Array, a: jax.Array, b: jax.Array, scale: float) -> jax.Array:
    """`kernel` plus `scale` times the factors' product, summed in at least fp32 at the run's precision
    for one (`exact_float32`) and stored in the kernel's dtype, as PEFT's `merge_and_unload` does: each
    expert's of a bank (`[experts, in, out]`) its own factors' (the axes both factors lead with past the
    kernel's own)."""
    dtype = at_least_fp32(kernel.dtype)
    batch = tuple(range(a.ndim + b.ndim - 2 - kernel.ndim))
    product = functools.partial(jax.lax.dot_general, dimension_numbers=(((a.ndim - 1,), (len(batch),)),
                                                                         (batch, batch)),
                                precision=exact_float32(None))
    delta = accumulated(product, a.astype(dtype), b.astype(dtype))
    return (kernel.astype(dtype) + scale * delta).astype(kernel.dtype)


_RUN_ALIKE = {"scanned_like": LAYERS, "depth_like": DEPTHS}
"""The methods by which a decoder asks what a layer or a prediction depth runs as, each by the prefix of the
modules it asks of (`CausalTransformer`)."""


def _targets_under(targets: Mapping[Path, object], root: Path, path: Path) -> bool:
    """Whether a target lies at or under the module at `path` below `root`, as named or as the layers of the
    scanned run it is in (`sharding.scanned_layers`)."""
    paths = (path, *(scanned_layers(path) or ()))
    return any(target[:len(root) + len(held)] == (*root, *held) for target in targets for held in paths)


def _target_at[T](targets: Mapping[Path, T], root: Path, path: Path) -> T | None:
    """The target of the module at `path` below `root`, as named or seen through the scanned run that runs
    it (`sharding.scanned_layers`): its layers', which agree, since a decoder runs layers adapted otherwise as
    runs of their own (`CausalTransformer.scanned_like`)."""
    if (*root, *path) in targets:
        return targets[(*root, *path)]
    found = {targets.get((*root, *held)) for held in scanned_layers(path) or ()}
    if not found or found == {None}:
        return None
    assert len(found) == 1, f"{'/'.join(path)} runs layers adapted otherwise as one scanned run"
    return found.pop()


def _stored_target[T](targets: Mapping[Path, T], root: Path, path: Path) -> T | None:
    """The target of the module at `path` below `root`, a pipeline stage's layer standing for each
    stored layer it runs (`stored_paths`), whose targets must agree, since the stages run one program
    over one stacked factor pair."""
    found = {_target_at(targets, root, held) for held in stored_paths(path)}
    if len(found) > 1:
        raise ValueError(f"{'/'.join(path)} runs the layers of every pipeline stage, whose adapter targets "
                         f"differ; a pipeline stacks one factor pair over all of them")
    return found.pop()


@dataclass(frozen=True)
class _Bound:
    """An adapter's settings, held once by the model it adapts (its branch, `_Branch`) and read by its
    `Adapter`, `merge`, `save` and the model's record: `targets` the adapted modules' paths with their
    rank and alpha, `rslora`, `dropout`, `layouts` the bindings by the name a file stores each module
    under, and `bases` the published model each component was bound to (`""` for a decoder's or a
    registry-built model's one unnamed component), which `save` names in that component's PEFT config;
    a component bound to a local directory or a model built from its class has none."""

    targets: Mapping[Path, Target]
    rslora: bool = False
    dropout: float = 0.0
    layouts: Mapping[str, WeightLayout] = dataclasses.field(default_factory=dict)
    bases: Mapping[str, AdapterBase] = dataclasses.field(default_factory=dict)
    names: tuple[str, ...] = ()
    """An adapter set's adapters (`AdapterSet`), whose factors each target stacks; none for one adapter."""
    scales: Mapping[Path, tuple[float, ...]] = dataclasses.field(default_factory=dict)
    """A set's scale of each target, adapter by adapter, zero where an adapter leaves the target be."""
    routed: Mapping[Path, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    """The groups of each expert bank a set's adapters train whole, an expert and an adapter each
    (`expert_adapters.variant_slices`), by its kernel's path."""
    trained: Mapping[str, WeightLayout] = dataclasses.field(default_factory=dict)
    """The base's tensors the adapter trains whole (`LoRA.trained`), by the name a file stores each under."""
    saved: tuple[str, ...] = ()
    """The entries that select `trained` (`LoRA.trained`, PEFT's `modules_to_save`), which a saved config
    names; none, each tensor's module."""

    @functools.cached_property
    def slices(self) -> Mapping[Path, tuple[int, ...]]:
        """Each expert bank's kernel (by its path in the model's own tree) of which `trained` names some
        experts alone (`WeightLayout.expert_index`, a tensor joining several banks' in each of them), with
        those experts in order: trained as their own leaf (`KEPT_EXPERTS`), the bank frozen, so no other
        expert moves (row 19306: the bank trained whole); none of a bank a tensor `trained` names trains
        whole."""
        whole = {path for layout in self.trained.values() if layout.expert_index is None
                 for path in layout.paths}
        experts: dict[Path, set[int]] = {}
        for layout in self.trained.values():
            if layout.expert_index is not None:
                for path in set(layout.paths) - whole:
                    experts.setdefault(path, set()).add(layout.expert_index)
        return {**{path: tuple(sorted(held)) for path, held in experts.items()}, **self.routed}

    @functools.cached_property
    def kept(self) -> frozenset[Path]:
        """The leaves `trained` binds, by their paths in the model's own tree: each tensor's own, and a bank's
        trained experts' leaf (`KEPT_EXPERTS`) in its kernel's place (`slices`)."""
        whole = {path for layout in self.trained.values() for path in layout.paths} - set(self.slices)
        return frozenset({*whole, *((*path[:-1], KEPT_EXPERTS) for path in self.slices)})

    def sliced(self, variables: Variables) -> Variables:
        """`variables` (the model's own tree) with each bank's trained experts their own leaf (`KEPT_EXPERTS`,
        `slices`), read off its kernel where the tree holds none yet (a checkpoint's holds its own)."""
        whole = thaw(variables)
        added: dict = {}
        for path, experts in self.slices.items():
            if not _holds(whole, (*path[:-1], KEPT_EXPERTS)):
                bank = _own_leaf(whole, path)
                rows = (jax.ShapeDtypeStruct((len(experts), *bank.shape[1:]), bank.dtype)
                        if isinstance(bank, jax.ShapeDtypeStruct) else jnp.asarray(bank[np.asarray(experts)]))
                _insert(added, (*path[:-1], KEPT_EXPERTS), rows)
        return overlay(variables, added) if added else variables

    def exported(self, layout: WeightLayout, variables: Variables) -> np.ndarray:
        """The tensor `trained`'s `layout` writes out of `variables` (the model's own tree), as the bank a
        merge composes holds it: an expert trained alone (`slices`) off its own leaf (`KEPT_EXPERTS`) in its
        bank's dtype, no bank built around it (row 19323: a save composed every layer's bank anew, a second
        bank resident beside the first, to write one row)."""
        if layout.expert_index is None:
            return layout.export(variables)
        held: dict = {}
        for path in layout.paths:
            bank, experts = _node(variables, path), self.slices.get(path)
            stored, row = ((bank, layout.expert_index) if experts is None else
                           (_node(variables, (*path[:-1], KEPT_EXPERTS)), experts.index(layout.expert_index)))
            _insert(held, path, expert_matrix(stored, row, bank))
        return dataclasses.replace(layout, expert_index=None).export(held)

    def composed(self, variables: Variables) -> Variables:
        """`variables` (one `params` collection, the model's own tree) with each bank's trained experts
        (`KEPT_EXPERTS`) set into its kernel and their leaf gone: the bank a merge keeps."""
        if not self.slices:
            return variables
        written = {path: with_experts(_node(variables, path), _node(variables, (*path[:-1], KEPT_EXPERTS)),
                                       experts) for path, experts in self.slices.items()}
        dropped = {(*path[:-1], KEPT_EXPERTS) for path in self.slices}
        laid: dict = {}
        for path, kernel in written.items():
            _insert(laid, path, kernel)
        return select(overlay(variables, laid), lambda path: path not in dropped)

    def trains(self, path: Path) -> bool:
        """Whether the leaf at `path` trains: a target's factor, or a leaf of a tensor trained whole."""
        return (path[-1] in FACTORS and path[:-1] in self.targets) or path in self.kept


@dataclass(frozen=True)
class _Branch:
    """The interceptor an adapted model runs under: the adapter branch `bound` describes on every
    target module's `__call__`."""

    bound: _Bound
    root: Path = ("params",)
    rows: jax.Array | None = dataclasses.field(default=None, compare=False)
    """Each row's adapter of a call to an adapter set's model (`AdapterSet`), as the call names them (its
    `adapters`), for the adapted projections the call reaches: the interceptor its `apply` runs the call
    under holds them, the call's own, traced where it is traced (no context variable, whose traced value no
    kernel's price could state). None names none."""

    @property
    def targets(self) -> Mapping[Path, Target]:
        return self.bound.targets

    @property
    def rslora(self) -> bool:
        return self.bound.rslora

    @property
    def dropout(self) -> float:
        return self.bound.dropout

    @functools.cached_property
    def _sliced(self) -> Mapping[Path, tuple[int, ...]]:
        """Each bank module some experts of which train whole, with those experts (`_Bound.slices`)."""
        return {path[:-1]: experts for path, experts in self.bound.slices.items()}

    @property
    def _variants(self) -> int:
        """The groups an expert its banks' dispatch counts: over a set, its adapters and the base alone."""
        return len(self.bound.names) + 1 if self.bound.names else 1

    def reaches(self, module: nn.Module) -> bool:
        """Whether the branch may intercept `module`'s own call (`inspection.reaching`): one it adapts or
        trains experts of whole, or holding either; never an untargeted one (a sparse attention's indexer)."""
        return any(_targets_under(targets, self.root, path)
                   for path in stored_paths(module.path) for targets in (self.targets, self._sliced))

    def _alike(self, module: nn.Module, prefix: str, index: int) -> tuple[tuple, tuple]:
        """What a layer of `module` at `index` runs as beside its stack (`CausalTransformer.scanned_like`,
        `depth_like`, by `prefix`): its targets with their scales and its sliced experts, by path below it, as
        a scanned run stacks one factor pair over its layers; at each layer of a scanned run holding `module`
        (a decoder a mixer runs, `sharding.scanned_layers`), whose targets agree, as its layers are alike."""
        layers = [(*self.root, *parent, f"{prefix}{index}")
                  for parent in (module.path, *(scanned_layers(module.path) or ()))]
        own = {path[len(layer):]: (target, self.bound.scales.get(path)) for layer in layers
               for path, target in self.targets.items() if path[:len(layer)] == layer}
        sliced = {path[len(layer):]: experts for layer in layers
                  for path, experts in self._sliced.items() if path[:len(layer)] == layer}
        return tuple(sorted(own.items())), tuple(sorted(sliced.items()))

    def __call__(self, next_fun, args, kwargs, context):
        module = context.module
        root = self.root
        if (prefix := _RUN_ALIKE.get(context.method_name)) is not None:
            index = args[0] if args else kwargs["index"]
            return next_fun(*args, **kwargs), *self._alike(module, prefix, index)
        if context.method_name == "nonlinear_input":
            # A layer asks whether its submodule is linear in its input on
            # this call (`MultiHeadLatentAttention.nonlinear_input`): the
            # branch's dropout draws on it, on a target at or under it under
            # a dropout stream.
            name = args[0] if args else kwargs["name"]
            return next_fun(*args, **kwargs) or bool(
                self.dropout and module.has_rng("dropout")
                and any(_targets_under(self.targets, root, path)
                        for path in stored_paths((*module.path, name))))
        if context.method_name == "setup" and isinstance(leaf := context.module, StackedLeaf):
            # A targeted expert bank's factors, and a stacked leaf's slices that train whole, declared where
            # its parameters are (its module's setup).
            next_fun(*args, **kwargs)
            if isinstance(leaf, ExpertBank) and (
                    target := _stored_target(self.targets, root, module.path)) is not None:
                held = leaf.num_experts if target.experts is None else len(target.experts.ids)
                declared_factors(module, leaf.kernel_axes or (),
                                 factor_shapes((held, leaf.in_features, leaf.features), 1, target.rank,
                                               batch=1),
                                 whole=target.experts is None, variants=self._variants,
                                 dispatch=leaf.dispatch)
            if (slices := _stored_target(self._sliced, root, module.path)) is not None:
                declared_slices(module, leaf, slices, self._variants if isinstance(leaf, ExpertBank) else 1)
            return None
        if context.method_name == "low_rank" and isinstance(context.module, ExpertBank):
            # An expert bank's update (`ExpertBank.low_rank`), which its layer's dispatch adds to each of
            # its grouped products (`expert_low_rank`).
            target = _stored_target(self.targets, root, module.path)
            if target is None:
                return next_fun(*args, **kwargs)
            return self._expert_update(module, target)
        if context.method_name == "variants" and self.bound.names and isinstance(context.module, ExpertBank):
            # The adapters a set's rows run under over an expert bank any of them adapts
            # (`ExpertBank.variants`), which its layer's dispatch routes apart.
            if (_stored_target(self.targets, root, module.path) is None
                    and _stored_target(self._sliced, root, module.path) is None):
                return next_fun(*args, **kwargs)
            return Variants(self._variants, self._named_rows(module))
        if self._sliced and context.method_name in ("kept", "__call__") and (
                slices := _stored_target(self._sliced, root, module.path)) is not None:
            # The slices a leaf's reader takes in their places, as the adapter stores them, the reader
            # rounding them to the leaf's dtype as a merge holds them (`Kept`): of a module that hands its
            # reader none, no product would read them.
            if not isinstance(context.module, StackedLeaf):
                raise ValueError(f"{'/'.join((*root, *module.path))} holds a leaf the adapter trains slices "
                                 f"{list(slices)} of alone, which {type(module).__name__} reads whole")
            if context.method_name == "kept":
                selected = meta.unbox(module.get_variable("params", KEPT_EXPERTS))
                return Kept(slices, jnp.asarray(fetched(selected)))
        if context.method_name == "applied_kernel":
            # A model asks for the kernel its submodule multiplies by
            # (`CausalTransformer.applied_kernel`): a target's carries the
            # branch's update, as `LoRA.merge` sums it.
            name = args[0] if args else kwargs["name"]
            kernel = next_fun(*args, **kwargs)
            target = _stored_target(self.targets, root, (*module.path, name))
            if target is None:
                return kernel
            if self.bound.names:
                raise ValueError(f"{'/'.join((*root, *module.path, name))} multiplies by a kernel merged "
                                 "with its adapter's update, one kernel for every row; an adapter set adds "
                                 "each row's own, so serve this model one adapter at a time")
            child = getattr(module, name)
            a, b = fetched(_held_factors(child))
            return _updated(kernel, a, b, _scale(target, self.rslora))
        target = (_stored_target(self.targets, root, module.path)
                  if context.method_name in ("__call__", "_linear") else None)
        if target is None or not _linear_site(context, "/".join(root + module.path)):
            return next_fun(*args, **kwargs)
        x = args[0] if args else kwargs["inputs"]
        factors = _held_factors(module) if module.has_variable("params", "lora_A") else None
        if factors is not None and (fused := self._fused(module, x, target, factors)) is not None:
            return fused
        output = next_fun(*args, **kwargs)
        axes, batch_dims = _contractions(module, x.ndim)
        if batch_dims:
            raise TypeError(f"{'/'.join(root + module.path)} contracts with batch dims")
        if factors is not None:
            # A frozen FP8 site holds no kernel past init (`_fp8_packed`); its factors hold their shapes.
            a, b = fetched(factors)
        else:
            # Each factor declares its kernel's axes on its side of the rank, as its kernel's box names
            # them (`nn.get_partition_spec`, empty for a kernel that names none).
            kernel = module.get_variable("params", "kernel")
            names, shape = tuple(nn.get_partition_spec(kernel)), meta.unbox(kernel).shape
            a, b = (module.param(factor, declared(init, factor_axes(names, factor, len(side))), side,
                                 FACTOR_DTYPE)
                    for factor, init, side in zip(LOW_RANK_FACTORS, (INIT_A, INIT_B),
                                                  factor_shapes(shape, len(axes), target.rank), strict=True))
        # The branch drops out its input when the forward carries the
        # dropout stream, which is how a training forward is marked; an
        # evaluation forward carries none.
        if self.bound.names:
            rows, scale = self._selected(module, x)
            # A row of the base model alone computes with any adapter's factors and keeps the base's output.
            own = jnp.maximum(rows, 0)
            per_row = (-1, *(1,) * (output.ndim - 1))
            adapted = output + _low_rank(module, x, a[own], b[own], scale[own].reshape(per_row), axes,
                                         rowwise=True)
            return jnp.where((rows >= 0).reshape(per_row), adapted, output)
        if self.dropout and module.has_rng("dropout"):
            x = Dropout(self.dropout, deterministic=False)(x)
        return output + _low_rank(module, x, a, b, _scale(target, self.rslora), axes, rowwise=False)

    def _fused(self, module: nn.Module, x: jax.Array, target: Target,
               factors: tuple[jax.Array, jax.Array]) -> jax.Array | None:
        """The site's adapted output as one template product (`low_rank.low_rank`, row 1304) where its
        selector takes it (`low_rank.LOW_RANK`: wherever the run's recipe takes none of it) and the site is a
        plain dense layer it takes: initialized, its kernel a matrix, a product of its own (no quantizing
        product class), no adapter set's rows, no dropout drawn on the branch; its operands promoted as the
        layer promotes them, its bias added after. None everywhere else, where the base product and the
        update run apart."""
        if (self.bound.names or not _plain_dense(module) or module.is_initializing()
                or not module.has_variable("params", "kernel")):
            return None
        if self.dropout and module.has_rng("dropout"):
            return None
        kernel = meta.unbox(module.get_variable("params", "kernel"))
        # A plain Dense contracts `x`'s last axis, with no batch axes.
        if (kernel.ndim != 2 or module.dot_general_cls is not None
                or module.dot_general not in (None, float32_dot_general)
                or module.promote_dtype is not promote_dtype):
            return None
        a, b = factors
        bias = meta.unbox(module.get_variable("params", "bias")) if module.use_bias else None
        # The dtype the layer promotes its operands and bias to, and the adapter its factors (`_low_rank`).
        dtype = jnp.dtype(canonicalize_dtype(x, kernel, a, b, bias, dtype=module.dtype))
        case = low_rank.LowRankCase(recipe_takes(*kernel.shape), dtype, launched_whole(x, kernel, a, b, bias))
        if selection.select(low_rank.LOW_RANK, case).kernel != "fused":
            return None
        kernel, bias, a, b = fetched((kernel, bias, a, b))
        x, kernel, a, b, bias = promote_dtype(x, kernel, a, b, bias, dtype=module.dtype)
        rows = x.reshape(-1, x.shape[-1])
        out = low_rank.low_rank(rows, kernel, a, b, _scale(target, self.rslora), out_dtype=x.dtype,
                            precision=module.precision)
        out = out.reshape(*x.shape[:-1], kernel.shape[1])
        # The bias added as the layer adds it (`dense._biased`).
        return out if bias is None else biased(out, bias)

    def _expert_update(self, module: nn.Module, target: Target) -> LowRank:
        """The low-rank update of the expert bank at `module` (`ExpertBank.low_rank`): its factors at the
        target's scale (a set's at each adapter's own where those holding any differ), of the experts it
        adapts, and where its branch drops its input, the dropout's key for the call."""
        variants = self._variants
        a, b = fetched(_held_factors(module))
        scale: float | tuple[float, ...] = _scale(target, self.rslora)
        if self.bound.names:
            scales = _stored_target(self.bound.scales, self.root, module.path) or ()
            held = {each for each in scales if each}
            scale = held.pop() if len(held) == 1 else (*scales, 0.0)
        groups = (None if target.experts is None else
                  Groups(tuple(expert * variants + place for expert in target.experts.ids
                               for place in range(variants)), target.experts.count * variants))
        rate = self.dropout if self.dropout and module.has_rng("dropout") else 0.0
        return LowRank(LowRankSite(scale, rate, groups), a, b, module.make_rng("dropout") if rate else None)

    def _named_rows(self, module: nn.Module) -> jax.Array:
        """An adapter set's rows (`rows`), as the call reaching `module` names them."""
        if self.rows is None:
            raise ValueError(f"{'/'.join((*self.root, *module.path))} adds each row's adapter of a set, and "
                             "this call names none: name each row's adapter as its `adapters` "
                             "(`apply(..., adapters=rows)`)")
        return self.rows

    def _selected(self, module: nn.Module, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """An adapter set's rows at `module` (`AdapterSet`), as the call names them (`rows`), and the
        target's scale, adapter by adapter: each row of `x` runs its own adapter's factors."""
        rows = self._named_rows(module)
        if x.shape[0] != rows.shape[0]:
            raise ValueError(f"{'/'.join((*self.root, *module.path))} receives {x.shape[0]} rows, not the "
                             f"{rows.shape[0]} the call's adapters name, so its rows' adapters are unknown")
        return rows, jnp.asarray(_stored_target(self.bound.scales, self.root, module.path), jnp.float32)


def _low_rank(module: nn.Module, x: jax.Array, a: jax.Array, b: jax.Array, scale: float | jax.Array,
              axes: tuple[int, ...], *, rowwise: bool) -> jax.Array:
    """The adapter's update at `module`: `x` through the factors `a` and `b`, contracted over `axes`, in
    at least float32 at the module's precision, times `scale`. `rowwise` factors carry each row of `x`'s
    own on a leading axis (an adapter set's, `[B, *in, r]` and `[B, r, *out]`), and `scale` each row's."""
    batch = ((0,), (0,)) if rowwise else ((), ())
    x, a, b = promote_dtype(x, a, b, dtype=module.dtype)
    hidden = float32_dot_general(x, a, ((axes, tuple(range(int(rowwise), len(axes) + int(rowwise)))), batch),
                                 precision=module.precision)
    delta = float32_dot_general(hidden, b, (((hidden.ndim - 1,), (int(rowwise),)), batch),
                                precision=module.precision)
    return jnp.asarray(scale, delta.dtype) * delta


def _refusing_counts(model: nn.Module, base: type[nn.Module], *protocols) -> type[nn.Module]:
    """Inherited geometry describes the native forward, not the added factors."""
    def missing(self, *args, **kwargs) -> float:
        raise MissingFlopsCount(f"{type(model).__name__} needs declared adapter matrix usage "
                                "and parameter work for this geometry")

    methods = {name: nn.nowrap(missing) for protocol in protocols for name in vars(protocol)
               if name.endswith('_flops') and hasattr(model, name)}
    return type('UncountedAdapter', (base,), methods)


def _logits_adapter(base: type[nn.Module]) -> type[nn.Module]:
    """Extend a counted adapter with vocabulary-head and prediction-depth FLOP counts."""

    class LogitsAdapter(base):
        @nn.nowrap
        def _prediction(self, lengths, prediction_lengths):
            """The unadapted model's prediction counts, `(forward, parameter)`, and the adapter's forward
            over the prediction matrices' usage, which each prediction count adds."""
            original = unadapted(self)
            if not isinstance(original, CountedPredictionParameters):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared prediction matrix work")
            usage = partial(original.prediction_matrix_usage, prediction_lengths=prediction_lengths)
            return (original.prediction_flops(lengths, prediction_lengths=prediction_lengths),
                    original.prediction_parameter_flops(lengths, prediction_lengths=prediction_lengths),
                    self._adapter_forward(lengths, usage=usage))

        @nn.nowrap
        def prediction_flops(self, lengths, *, prediction_lengths=None) -> float:
            forward, _, adapter = self._prediction(lengths, prediction_lengths)
            return forward + adapter

        @nn.nowrap
        def prediction_parameter_flops(self, lengths, *, prediction_lengths=None) -> float:
            _, learned, adapter = self._prediction(lengths, prediction_lengths)
            return learned + adapter

        @nn.nowrap
        def prediction_training_flops(self, lengths, *, prediction_lengths=None) -> float:
            return frozen_training_flops(*self._prediction(lengths, prediction_lengths))

        @nn.nowrap
        def logits_flops(self, lengths) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            return original.logits_flops(lengths) + self._adapter_forward(lengths, logits=True)

        @nn.nowrap
        def logits_training_flops(self, lengths) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            # The vocabulary head is frozen whole: all its forward work takes no weight gradient.
            head = original.logits_flops(lengths)
            return frozen_training_flops(head, head, self._adapter_forward(lengths, logits=True))

        @nn.nowrap
        def selected_logits_flops(self, lengths, columns) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            if self._adapter_forward(lengths, logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                # Adapted or full-only head matrices lack an `OutputTable`, so scoring calls full logits.
                return self.logits_flops(lengths)
            return original.selected_logits_flops(lengths, columns)

        @nn.nowrap
        def admits_output_table(self, variables=None) -> bool:
            original = unadapted(self)
            if self._adapter_forward(np.ones((1,), np.int64), logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                return False
            return original.admits_output_table(variables)

        @nn.nowrap
        def selected_logits_training_flops(self, lengths, columns) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            if self._adapter_forward(lengths, logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                return self.logits_training_flops(lengths)
            head = original.selected_logits_flops(lengths, columns)
            return frozen_training_flops(head, head)

    return LogitsAdapter


def _counted_adapter(model: nn.Module, branch: _Branch) -> type[nn.Module]:
    """An adapter adds analytical work only to capabilities its wrapped model declares."""
    base = _refusing_counts(model, type(model), CountedImages, CountedMultimodal, CountedSequences,
                            CountedSpatial, CountedConditionedSpatial, CountedVideo)
    bindings = {layout.paths[0][:-1]: layout for layout in branch.bound.layouts.values()
                if len(layout.paths) == 1}

    class CountedAdapter(base):
        @nn.nowrap
        def _adapter_forward(self, lengths, *, logits: bool = False,
                              usage: Callable[[Path, np.ndarray], np.ndarray] | None = None) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedMatrixUsage):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared adapter matrix usage")
            total = 0.0
            for path, target in branch.targets.items():
                layout = bindings.get(path)
                # The matrix each row multiplies, `[out, in]` however stored: an expert's of a bank.
                if layout is None or len(layout.shape) - (layout.expert_index is None
                                                          and expert_kernel(layout.paths[0])) != 2:
                    raise MissingFlopsCount(f"adapter {'/'.join(path)} needs bound two-axis matrix geometry")
                out, inner = layout.shape[-2:]
                positions = (original.matrix_usage(path, lengths, logits=logits) if usage is None
                             else usage(path, lengths))
                # A bank's tokens reach the experts adapted alone as often as any others, an even routing's.
                reached = 1.0 if target.experts is None else len(target.experts.ids) / target.experts.count
                total += reached * projection_flops(positions, out + inner, target.rank)
            return total

        @nn.nowrap
        def model_flops(self, lengths) -> float:
            """Actual forward work, including factors, distinct from training work."""
            return counted_flops(unadapted(self), lengths) + self._adapter_forward(lengths)

        @nn.nowrap
        def parameter_flops(self, lengths) -> float:
            return parameter_flops(unadapted(self), lengths) + self._adapter_forward(lengths)

        @nn.nowrap
        def training_flops(self, lengths) -> float:
            """Frozen base maps get 4N, factors 6N; state/attention retain 3*forward.

            Frozen matrices are charged 4N throughout, including the first
            layer's input projections, whose input gradient a frozen
            embedding never needs.
            """
            original = unadapted(self)
            forward = counted_flops(original, lengths)
            learned = parameter_flops(original, lengths)
            return frozen_training_flops(forward, learned, self._adapter_forward(lengths))

    if isinstance(model, CountedLogits):
        return _logits_adapter(CountedAdapter)
    if isinstance(model, Counted):
        return CountedAdapter
    return _refusing_counts(model, base, CountedParameters, CountedTraining, CountedLogitsTraining,
                            CountedSelectedLogitsTraining, CountedPredictions, CountedPredictionParameters,
                            CountedPredictionTraining)


def _fp8_packed(model: nn.Module, variables: Variables) -> dict:
    """`variables` with the frozen FP8 kernels of the record `model` computes
    under packed from its `FROZEN` base (`InputQuantization.packed`), the
    only kernels an adapter never trains, in place of those kernels: the
    product never reads them (`frozen_fp8_dense`), and a merge decodes them
    (`frozen_fp8_kernel`)."""
    records = [layer._dew_wrapper() for layer in wrapper_layers(type(model))[1]]
    record = next((wrapper for wrapper in records if isinstance(wrapper, InputQuantization)), None)
    if record is None or not record.frozen_fp8:
        return dict(variables)
    base = variables[FROZEN]
    packed = jax.eval_shape(record.packed, base) if _shaped(base) else record.packed(base)
    sites = {tuple(site.split("/")) for site in record.frozen_fp8}
    frozen = select(variables[FROZEN], lambda path: not (path[-1] == "kernel" and path[:-1] in sites))
    return {**variables, FROZEN: frozen, QUANTIZATION: overlay(variables.get(QUANTIZATION, {}), packed)}


_PLANNING: contextvars.ContextVar[frozenset[_View]] = outside_pricing(
    contextvars.ContextVar("lora_planning", default=frozenset()))
"""The views whose plan the calling context is making (`_View.plan`): each thread and task its own, so a
view's discovery of its adapted stack's runs, which calls the adapted model again, reads the store as it is
there and nowhere else."""


@dataclasses.dataclass(frozen=True)
class _Plan:
    """How an adapted call reads its store (`_View`): the runs it cuts onto their layers (`cuts`) and the
    packed groups it splits (`splits`), each at its place in the store."""
    cuts: tuple[RunCut, ...]
    splits: tuple[ProjectionGroup, ...]


class _View:
    """How an adapter's model reads the store it holds as its caller holds it (a loaded task's: its groups
    packed, its runs stacked by stage where its decoder scans) in each call: each run the adapted stack
    runs apart from the store's (a layer adapted otherwise than the rest of its run, `scanned_like`) cut
    onto its layers (`layer_names.cut_runs`), and each packed group a target names a member of split into
    its members where the store holds it (`projections.targeted_groups`), both as slices of the store the
    call holds while it runs and keeps none of after, every other run and group read as the model reads its
    own store. The plan is read off the store's shapes once a layout (`_Plan`), and the slices taken by one
    program (`owned_program`), inlined into a traced call's, of its own outside one, or where they lie
    where the host holds leaves of the store."""

    def __init__(self, model: nn.Module, branch: _Branch, targeted: frozenset[Path]) -> None:
        self.model, self.branch, self.targeted = model, branch, targeted
        # Complete plans alone, each immutable, appended once made: a call that finds none makes its own.
        self.plans: dict[Hashable, list[tuple[nn.Module, _Plan]]] = {}
        self.program = owned_program(self._read, static_argnames=("plan",))

    def __call__(self, adapted: nn.Module, variables: Variables) -> Variables:
        if self in _PLANNING.get():
            # The adapted stack read off the store's own layout while this call makes its plan (`_cuts`),
            # this call's context's alone: a call another thread makes reads its own plan.
            return variables
        plan = self.plan(adapted, variables)
        if not (plan.cuts or plan.splits):
            return variables
        if _shaped(variables):
            return jax.eval_shape(functools.partial(self._read, plan=plan), variables)
        if not all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(variables)):
            # A store some of whose leaves the host holds (`dew.inference.banks`) is read where they lie.
            return self._read(variables, plan)
        return self.program(variables, plan=plan)

    def _read(self, variables: Variables, plan: _Plan) -> Variables:
        return split_held_groups(cut_runs(variables, plan.cuts), plan.splits)

    def plan(self, adapted: nn.Module, variables: Variables) -> _Plan:
        """The plan of `adapted`'s call over a store of `variables`' layout, read once a layout and model."""
        shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), variables)
        layout = (jax.tree.structure(shapes),
                  tuple((leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(shapes)))
        held = self.plans.setdefault(layout, [])
        known = next((plan for model, plan in tuple(held) if model == adapted), None)
        if known is None:
            with scoped(_PLANNING, _PLANNING.get() | {self}):
                cuts = self._cuts(adapted, shapes)
            cut = jax.eval_shape(functools.partial(cut_runs, cuts=cuts), shapes)
            known = _Plan(cuts, targeted_groups(self.model, shapes, self.targeted, held_in=cut,
                                                planned_from=_bare(shapes)))
            held.append((adapted, known))
        return known

    def _cuts(self, adapted: nn.Module, shapes: Variables) -> tuple[RunCut, ...]:
        """The runs a store stacked by stage holds that `adapted`'s stack runs otherwise than the base's
        (a run of the base's whose layers it does not stack as one, `StackView.staged_layers`), each read
        onto its layers at their rows (`StackView.run_at`)."""
        if not (isinstance(self.model, StagedStacks) and stacked_by_stage(shapes)):
            return ()
        stages = stage_count(dict(shapes).get("params", {}))
        bases = self.model.stage_sites(_bare(shapes), stages)
        # The adapted model's runs, its own `apply` running it under its interceptor (`read_over`).
        runs = {(site.root, site.namespace, site.view.prefixes): site.view
                for site in adapted.stage_sites(shapes, stages)}
        cuts = []
        for site in bases:
            node = shapes
            for key in (*site.root, "params", *site.namespace):
                node = node.get(key, {})
            ours = runs.get((site.root, site.namespace, site.view.prefixes))
            for keys in _stage_keys(site.view, node.get("stages", {})):
                staged = site.view.staged_layers(keys)
                theirs = None if ours is None else ours.staged_layers(keys)
                if staged is None or (theirs is not None and list(theirs[0]) == list(staged[0])):
                    continue
                rows = [(layer, site.view.run_at(node, layer)) for layer in staged[0]]
                cuts.append(RunCut(site.root, site.namespace, keys,
                                   tuple((layer, at[1]) for layer, at in rows if at is not None)))
        return tuple(cuts)


def _stage_keys(view, staged: Mapping) -> list[tuple[str, ...]]:
    """The keys below `stages` of each run `view` reads from `staged`: a run's name, or a periodic run's
    name and position (`StackView.staged_layers`)."""
    keys = []
    for name, node in staged.items():
        if view.staged_layers((name,)) is not None:
            keys.append((name,))
        else:
            keys += [(name, position) for position in node
                     if view.staged_layers((name, position)) is not None]
    return keys


def _adapted(model: nn.Module, bound: _Bound) -> nn.Module:
    """Return `model` computing the adapter branch `bound` describes in every target module.

    The result is an instance of a subclass of `model`'s class with the
    same fields and methods, so it builds, checks and generates as the model
    does. Its count adds the branch only where the model supplies geometry.
    `apply` folds `FROZEN` back into `params` and runs under the interceptor;
    `init` (Flax's dispatches through `init_with_output`) runs under it and
    splits what it draws, the factors under `params` and the rest under
    `FROZEN`. The class's record (`AdapterRecord`) is `bound`'s, written when a run asks for it.
    """
    base = type(model)
    if isinstance(base, Adapted):
        raise ValueError("The model is already adapted")
    branch = _Branch(bound)
    view = _View(model, branch, frozenset(bound.targets))
    adapted_base = _counted_adapter(model, branch)

    class Wrapped(adapted_base):
        # Staticmethods, or Flax would wrap the callables as module methods.
        _dew_lora_interceptor: ClassVar[Interceptor] = staticmethod(branch)
        _dew_lora_bound: ClassVar[_Bound] = bound
        _dew_wrapped: ClassVar[type[nn.Module]] = base
        # Its identity, which its name and module do not state: what made it (`dew._stated`'s "made class"),
        # of the model each method reads and the adapter's settings.
        _dew_made: ClassVar[tuple[Callable, tuple]] = (_adapted, (model, bound))

        @staticmethod
        def _dew_wrapper() -> AdapterRecord:
            return _record(bound)

        @staticmethod
        def _dew_layer_tree(variables: Variables) -> Variables:
            # The base's own tree, a layer at a time with every group apart (`Adapted._dew_layer_tree`).
            return model_tree(model, thaw(variables), planned_from=_bare(variables))

        def apply(self, variables, *args, adapters: jax.Array | None = None, **kwargs):
            # An adapter set's call names each row's adapter (`AdapterSet`), which its projections read from
            # the branch intercepting them (`_Branch.rows`); the store as the call reads it (`_View`),
            # planned before the branch intercepts the model.
            read = view(self, thaw(variables))
            rowed = branch if adapters is None else dataclasses.replace(branch, rows=adapters)
            with (INTERCEPTED(new_value=True), inspection.reaching(rowed, rowed.reaches),
                  adapter_dropping(bound.dropout)):
                return super().apply(read, *args, **kwargs)

        def init_with_output(self, *args, **kwargs):
            with (INTERCEPTED(new_value=True), inspection.reaching(branch, branch.reaches),
                  adapter_dropping(bound.dropout)):
                output, variables = super().init_with_output(*args, **kwargs)
            return output, _fp8_packed(model, dict(freeze(variables, bound.trains)))

    Wrapped.__name__ = Wrapped.__qualname__ = base.__name__
    return rebuilt(Wrapped, model)


@dataclass(frozen=True)
class AdapterBinding:
    """Where a file writes one target's weight: the name, the stored shape and
    the transpose from the native kernel. An expert bank written an expert
    apart (`WeightLayout.expert_index`) names each expert's in `experts`, in
    expert order (None for one the adapter binds none of), `name` the first
    it binds, `shape` and `transpose` each expert's matrix's."""

    name: str
    shape: tuple[int, ...]
    transpose: tuple[int, ...] | None
    experts: tuple[str | None, ...] = dataclasses.field(default=(), metadata={ADDED: True})


def _binding_record(binding: AdapterBinding) -> dict[str, JSON]:
    """A binding as its adapter's record holds it (`AdapterRecord.recorded_fields`), its experts where it
    names any."""
    return {"name": binding.name, "shape": list(binding.shape),
            "transpose": None if binding.transpose is None else list(binding.transpose),
            **({"experts": list(binding.experts)} if binding.experts else {})}


@dataclass(frozen=True)
class TrainedBinding:
    """Where a file writes one tensor an adapter trains whole (`LoRA.trained`): the leaves it is built
    of, by their native paths (`/`-joined), and how, as its `WeightLayout` states it."""

    paths: tuple[str, ...]
    shape: tuple[int, ...]
    transpose: tuple[int, ...] | None = None
    concatenate: int | None = None
    expert_index: int | None = None
    padded: int | None = None
    chunks: int | None = None

    @classmethod
    def of(cls, layout: WeightLayout) -> TrainedBinding:
        return cls(tuple('/'.join(path) for path in layout.paths), layout.shape, layout.transpose,
                   layout.concatenate, layout.expert_index, layout.padded, layout.chunks)

    def layout(self, name: str) -> WeightLayout:
        return WeightLayout(name, tuple(tuple(path.split('/')) for path in self.paths), self.shape,
                            self.transpose, self.concatenate, self.expert_index, padded=self.padded,
                            chunks=self.chunks)


@dataclass(frozen=True)
class AdapterRecord:
    """A bound adapter as a model's wrapper chain records it
    (`ModelConfig.wrappers`): each target's rank and alpha by its native
    module path, as `Target` holds them, and each target's binding, so the
    run's adapter, mixed ranks and all, saves with no source at hand. The
    checkpoint stores the factors."""

    targets: Mapping[str, Target]
    rslora: bool
    dropout: float
    layouts: Mapping[str, AdapterBinding]
    bases: Mapping[str, AdapterBase] = dataclasses.field(default_factory=dict)
    trained: Mapping[str, TrainedBinding] = dataclasses.field(default_factory=dict, metadata={ADDED: True})
    """The tensors the adapter trains whole (`LoRA.trained`), by the name a file writes each under."""
    saved: tuple[str, ...] = dataclasses.field(default=(), metadata={ADDED: True})
    """The entries that select `trained` (`LoRA.trained`), which a saved config names."""

    def __post_init__(self) -> None:
        for module, target in self.targets.items():
            _rank(f"the adapter record's {module}", target.rank)
            finite(target.alpha, f"the adapter record's {module}: alpha")
        _dropout("the adapter record", self.dropout)
        if not self.targets or any(not name or name in ('.', '..')
                                   for module in self.targets for name in module.split('/')):
            raise ValueError("adapter targets must be keyed by native module names, at least one")
        if not set(self.layouts) <= set(self.targets):
            raise ValueError("adapter layouts must be keyed by the adapter's own modules")

    def recorded_fields(self) -> Mapping[str, JSON]:
        """Its fields as a run records them (`dew.registry.Recorded`): those added since adapters were first
        recorded (`trained`, `saved`, a target's and a binding's `experts`, `_records.ADDED`) only where they
        hold any, so a plain adapter's record is the one it always was."""
        from dew.registry import record_fields

        record = record_fields(self, type(self))
        record["targets"] = {module: {"rank": target.rank, "alpha": target.alpha,
                                      **({} if target.experts is None else
                                         {"experts": {"ids": list(target.experts.ids),
                                                      "count": target.experts.count}})}
                             for module, target in self.targets.items()}
        record["layouts"] = {module: _binding_record(binding) for module, binding in self.layouts.items()}
        return {name: value for name, value in record.items()
                if name not in ("trained", "saved") or getattr(self, name)}

    def keeps_products_linear(self, train: bool) -> bool:
        """Where its branch drops nothing: outside training, or with no dropout
        (`dew.registry.Wrapper.keeps_products_linear`); the branch's own product is linear."""
        return not (train and self.dropout > 0)

    def apply(self, model: nn.Module) -> nn.Module:
        """`model` adapted as this record says, which is how a recorded run's
        model is rebuilt (`ModelConfig.build`); the checkpoint supplies the factors."""
        targets, layouts = self.bound()
        return _adapted(model, _Bound(targets, self.rslora, self.dropout, layouts, dict(self.bases),
                                      trained=self.trained_layouts(), saved=self.saved))

    def bound(self) -> tuple[dict[Path, Target], dict[str, WeightLayout]]:
        """The targets by native path and the bindings by the name a file writes them under, an expert
        bank written an expert apart one an expert."""
        targets = {tuple(module.split('/')): target for module, target in self.targets.items()}
        layouts = {}
        for module, binding in self.layouts.items():
            named = ([(index, name) for index, name in enumerate(binding.experts) if name is not None]
                     if binding.experts else [(None, binding.name)])
            for index, name in named:
                layouts[name.removesuffix('.weight').replace('/', '.')] = WeightLayout(
                    name, ((*module.split('/'), 'kernel'),), binding.shape, binding.transpose,
                    expert_index=index)
        return targets, layouts

    def trained_layouts(self) -> dict[str, WeightLayout]:
        """The tensors the adapter trains whole, by the name a file writes each under (`trained`)."""
        return {name: binding.layout(name) for name, binding in self.trained.items()}


def recorded_adapter(wrappers: Sequence[Wrapper]) -> AdapterRecord | None:
    """The LoRA bound among a model record's `wrappers` (`ModelConfig.wrappers`), or None."""
    return next((wrapper for wrapper in wrappers if isinstance(wrapper, AdapterRecord)), None)


def installed_adapter(model: nn.Module) -> AdapterRecord | None:
    """The LoRA bound among the wrappers `model`'s class was made in (`registry.wrapper_layers`), or None:
    read off the classes alone, never the model's fields, so a model holding one no record writes (a
    callable initializer) is read as any other."""
    return recorded_adapter([layer._dew_wrapper() for layer in wrapper_layers(type(model))[1]])


def _record(bound: _Bound) -> AdapterRecord:
    """The bound adapter as a model record holds it."""
    targets = bound.targets
    bindings: dict[Path, list[WeightLayout]] = {}
    for layout in bound.layouts.values():
        bindings.setdefault(layout.paths[0][:-1], []).append(layout)
    return AdapterRecord({'/'.join(path): targets[path] for path in sorted(targets)}, bound.rslora,
                         bound.dropout,
                         {'/'.join(path): _binding(bindings[path])
                          for path in sorted(targets) if path in bindings},
                         dict(bound.bases),
                         {name: TrainedBinding.of(layout) for name, layout in sorted(bound.trained.items())},
                         bound.saved)


def _binding(layouts: Sequence[WeightLayout]) -> AdapterBinding:
    """One target's binding of its `layouts`: its matrix's, or each expert's of a bank written apart."""
    named = {index: layout for layout in layouts if (index := layout.expert_index) is not None}
    if not named:
        whole, = layouts
        return AdapterBinding(whole.name, whole.shape, whole.transpose)
    first = named[min(named)]
    return AdapterBinding(first.name, first.shape, first.transpose,
                          tuple(None if (layout := named.get(index)) is None else layout.name
                                for index in range(max(named) + 1)))


def _own_leaf(variables: Variables, path: Path):
    """The parameter at `path` (a module's kernel, a table) whose slices an adapter trains whole: refused
    where a load serves it packed (a checkpoint's NVFP4 codes, `packed_weights`,
    `quantization.MatrixGeometry`), codes no step trains."""
    held: Mapping = variables
    for name in path[:-1]:
        held = held.get(name, {})
    if path[-1] not in held:
        raise ValueError(f"{'/'.join(map(str, path))} is packed (a checkpoint's NVFP4 codes served as they "
                         "are, `packed_weights`), whose codes no step trains: adapt it with factors, or load "
                         "the source without packed_weights to train its slices whole")
    return held[path[-1]]


def _node(tree: Mapping, path: Path) -> Mapping:
    node = tree
    for name in path:
        node = node[name]
    return node


def _holds(tree: Mapping, path: Path) -> bool:
    """Whether `tree` holds a leaf at `path`."""
    node = tree
    for name in path:
        if not isinstance(node, Mapping) or name not in node:
            return False
        node = node[name]
    return not isinstance(node, Mapping)


def _insert(tree: dict, path: Path, value) -> None:
    for name in path[:-1]:
        tree = tree.setdefault(name, {})
    tree[path[-1]] = value



def _shaped(tree) -> bool:
    return any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(tree))


@dataclass(frozen=True)
class _Factors:
    """Holds the source-layout bindings of one target's factors.

    `a` stores `[r, in]` and `b` `[out, r]`, PEFT's `lora_A.weight` and
    `lora_B.weight`, as transposed views of the tree's `[in..., r]` and
    `[r, out...]` leaves, derived from how the kernel itself is stored.
    `contracted` is how many of the kernel's axes past its `experts` are the
    input. An expert bank's (`[experts, in, out]`, `experts` 1) factors each
    hold the experts first, `[experts, in, r]` and `[experts, r, out]`,
    stored `[experts, r, in]` and `[experts, out, r]`, or one expert's slice
    of each where its source writes each expert apart (`WeightLayout.expert_index`).
    """

    module: Path
    kernel_shape: tuple[int, ...]
    contracted: int
    a: WeightLayout
    b: WeightLayout
    experts: int = 0

    def declare(self, leaves: dict, rank: int) -> None:
        for name, shape in zip(FACTORS, self.shapes(rank), strict=True):
            _insert(leaves, (*self.module, name), jax.ShapeDtypeStruct(shape, FACTOR_DTYPE))

    def shapes(self, rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the tree's `lora_A` and `lora_B` shapes at `rank` (`factor_shapes`)."""
        return factor_shapes(self.kernel_shape, self.contracted, rank, batch=self.experts)


def factor_shapes(kernel_shape: Sequence[int], contracted: int, rank: int, *,
                  batch: int = 0) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A kernel's `lora_A` and `lora_B` shapes at `rank`: its leading `batch` axes (an expert bank's experts)
    on both, then its `contracted` (input) axes and the rank; the rank, then its output axes."""
    lead, rest = tuple(kernel_shape[:batch]), tuple(kernel_shape[batch:])
    return (*lead, *rest[:contracted], rank), (*lead, rank, *rest[contracted:])


def _insert_factors(leaves: dict, module: Path, a, b) -> None:
    """Write one target's two factor leaves into `leaves`, under `FACTORS`, stored as `FACTOR_DTYPE`."""
    for name, value in zip(FACTORS, (a, b), strict=True):
        _insert(leaves, (*module, name), jnp.asarray(value, FACTOR_DTYPE))


def _bound_experts(layouts: Mapping[str, WeightLayout], variables: Variables
                   ) -> dict[Path, Groups | None]:
    """The experts of each bank `layouts` bind an expert apart (`WeightLayout.expert_index`), by its module's
    path: those they name, in order, None where they name its every one (`Target.experts`)."""
    named: dict[Path, set[int]] = {}
    for layout in layouts.values():
        if layout.expert_index is not None:
            named.setdefault(layout.paths[0][:-1], set()).add(layout.expert_index)
    banks = {module: matrix_geometry(variables, module).shape[0] for module in named}
    return {module: None if len(held) == banks[module] else Groups(tuple(sorted(held)), banks[module])
            for module, held in named.items()}


def _factors(name: str, layout: WeightLayout, variables: Variables, rank: int,
             held: Groups | None = None) -> _Factors:
    """Return the factor layouts of the kernel `layout` binds in `variables`: a matrix's, or an expert bank's
    (`expert_kernel`), written whole with its experts leading or an expert's matrix apart, whose factors are
    those of the experts `held` where they are some alone (`Target.experts`)."""
    if layout.paths[0][-1] != "kernel":
        raise ValueError(f"{name} is not a projection weight, so it takes no low-rank delta")
    if len(layout.paths) != 1 or layout.concatenate is not None:
        raise ValueError(
            f"{name} is assembled from several leaves of the model, and a low-rank "
            "delta on the assembled tensor does not split into one per leaf")
    kernel_shape = matrix_geometry(variables, layout.paths[0][:-1]).shape
    experts = int(len(kernel_shape) == 3 and expert_kernel(layout.paths[0]))
    whole = experts and layout.expert_index is None
    if layout.expert_index is not None and not experts:
        raise ValueError(f"{name} is expert {layout.expert_index} of {layout.paths[0]}, which is no expert "
                         "bank")
    transpose = layout.transpose or tuple(range(len(kernel_shape) - experts + whole))
    if whole and (len(layout.shape) != 3 or transpose[0] != 0 or layout.shape[0] != kernel_shape[0]):
        raise ValueError(f"{name} stores {layout.shape} of an expert bank of {kernel_shape} transposed "
                         f"{transpose}, not its experts first")
    # The matrix the layout stores: an expert's, past the bank's experts, where it holds a bank.
    shape, transpose = ((layout.shape[1:], tuple(axis - 1 for axis in transpose[1:])) if whole
                        else (layout.shape, transpose))
    if len(shape) != 2:
        raise ValueError(f"{name} stores {layout.shape}, not a [out, in] matrix")
    out, inner = shape
    stored = tuple(kernel_shape[experts + axis] for axis in transpose)

    def splits(k: int) -> bool:
        # The stored axes before `k` the output's, the rest the input's, which lead the kernel. Each side
        # holds an axis: an empty side's product is 1 too, so a one-feature kernel (an exit gate's
        # [emb, 1]) would otherwise read as all input (row 15728).
        return (math.prod(stored[:k]) == out and math.prod(stored[k:]) == inner
                and sorted(transpose[k:]) == list(range(len(stored) - k))
                and sorted(transpose[:k]) == list(range(len(stored) - k, len(stored))))
    split = next((k for k in range(1, len(stored)) if splits(k)), None)
    if split is None:
        raise ValueError(
            f"{name} stores [out, in] {layout.shape} from a kernel of {kernel_shape} "
            f"transposed {transpose}, whose input axes do not lead the kernel")
    contracted = len(stored) - split
    module = layout.paths[0][:-1]
    prefix = name.removesuffix(".weight")
    a, b = FACTORS
    lead = (0,) * whole
    row = layout.expert_index
    if held is not None:
        kernel_shape = (len(held.ids), *kernel_shape[1:])
        row = None if row is None else held.ids.index(row)
    order_a = (contracted, *transpose[split:])
    order_b = (*(1 + axis - contracted for axis in transpose[:split]), 0)
    return _Factors(
        module, kernel_shape, contracted,
        WeightLayout(stored_name(prefix, a), ((*module, a),), (*layout.shape[:whole], rank, inner),
                     (*lead, *(whole + axis for axis in order_a)), expert_index=row),
        WeightLayout(stored_name(prefix, b), ((*module, b),), (*layout.shape[:whole], out, rank),
                     (*lead, *(whole + axis for axis in order_b)), expert_index=row),
        experts)


def bound_layouts(model: nn.Module, variables: Variables,
                  layouts: Mapping[str, WeightLayout]) -> Mapping[str, WeightLayout]:
    """Return the projections an adapter can bind on `model`, by the name a file uses.

    A loaded source publishes `Pretrained.layouts`, the bindings its export
    runs backwards, and those names are the ones PEFT and Diffusers write.
    A model built from the registry has no published file, so its own module
    path under `params` is the name and its kernel in `variables` is the
    shape; that is the mapping this derives when none is given.

    A derived layout covers a two-axis kernel, which stores `[in, out]` and
    exports as PEFT's `[out, in]`, and an expert bank (`expert_kernel`),
    `[experts, in, out]`, which exports each expert's so, `[experts, out, in]`.
    Any other kernel of more axes splits into contracted and feature axes that
    the module decides and the tree does not record, so it carries no derived
    name and a target that asks for it is refused as unbound.
    """
    if layouts:
        return layouts
    derived = {".".join(module): _kernel_layout(module, shape)
               for module, shape in _kernels(unboxed(variables))
               if len(shape) == 2 or (len(shape) == 3 and expert_kernel(("params", *module, "kernel")))}
    if not derived:
        raise ValueError(
            f"this {type(model).__name__}'s variables hold no two-axis kernel to adapt; "
            f"pass the layouts of a loaded source, or train a model with Dense projections")
    return derived


def _bare(variables: Variables) -> Variables:
    """`variables` without an adapter's factors (`FACTORS`), each node that held nothing else gone with
    them: the store a model's own view of its runs reads (`layer_names.stored_layers`' `planned_from`),
    where a layer whose factors the store holds apart from its run would read as a run of its own."""
    def kept(node):
        if not isinstance(node, Mapping):
            return node
        held = {name: kept(child) for name, child in node.items() if name not in FACTORS}
        return {name: child for name, child in held.items() if not (isinstance(child, Mapping) and not child)}
    return kept(thaw(variables))


def layer_shapes(model: nn.Module, variables: Variables, *, banks: bool = False) -> Variables:
    """The shapes of `variables` as the model's own tree holds them (`model_tree`), each layer's weights
    under its own name and each packed group's members apart, read without building it: what an adapter
    binds its projections by and sizes its factors from over a store held otherwise (a loaded task's, each
    run stacked by stage and its groups packed), whose arrays it reads only as a call reads them (`_View`);
    with `banks`, a banked store's runs too (`stored_layers`: a host-owned state's frozen weights), each
    row read as its shape."""
    held = thaw(variables)
    # Each run read lazily (`StoredRow`), its rows' shapes alone kept, planned without what an adapter holds
    # of a layer apart (`_bare`).
    layered = stored_layers(model, held, banks=banks, lazily=True, planned_from=_bare(held))
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), layered)
    return jax.eval_shape(functools.partial(unpacked, model), shapes)


def _kernels(variables: Variables) -> Iterator[tuple[Path, tuple[int, ...]]]:
    """A plain, packed or frozen projection has the same module name.
    Its factors bind the logical kernel, independent of its storage.
    """
    for collection in ("params", QUANTIZATION):
        for path in traverse_util.flatten_dict(dict(variables.get(collection, {}))):
            if path[-1] == "kernel" or (collection == QUANTIZATION and path[-1] == FROZEN_FP8[0]):
                yield path[:-1], matrix_geometry(variables, ("params", *path[:-1])).shape


def _kernel_layout(module: Path, shape: tuple[int, ...]) -> WeightLayout:
    """The file's output axis precedes the input axis, inside any expert axis."""
    *experts, inner, out = shape
    lead = tuple(range(len(experts)))
    return WeightLayout(f"{'.'.join(module)}.weight", (("params", *module, "kernel"),),
                        (*experts, out, inner), (*lead, len(lead) + 1, len(lead)))


def _components(layouts: Mapping[str, WeightLayout]) -> frozenset[str]:
    """Return the named components these layouts bind.

    A pipeline source names each weight under the component that holds it,
    `unet/down_blocks...`; a decoder and a registry-built model name theirs
    under the model's own root, which is the one unnamed component the
    reference injects into and matches its patterns against.
    """
    return frozenset(layout.name.partition("/")[0]
                     for layout in layouts.values() if "/" in layout.name)


def _component(components: frozenset[str], module: str) -> tuple[str, str]:
    """Split one module name of a file into (component, name relative to it)."""
    component, _, relative = module.partition(".")
    return (component, relative) if component in components else ("", module)


_INERT_FIELDS = frozenset({"task_type", "inference_mode", "auto_mapping", "peft_version", "init_lora_weights",
                           "eva_config", "target_modules", "exclude_modules", "layers_to_transform",
                           "layers_pattern", "runtime_config", "megatron_core", "qalora_group_size"})
"""The PEFT `LoraConfig` fields (peft 0.21.2's) that change nothing a loaded adapter computes, so their values
need not be read: the config's record (its task, mode, auto classes and release), its initialization, which
its saved factors replace (EVA's records its ranks and scales in the patterns read), the modules it adapts,
which its weights state, how a run offloads it, Megatron's module path, and QA-LoRA's group size, which
only `use_qalora` reads. Every other field set to a value, beside those `_Config.read` reads, is one this
loader does not carry: an activated LoRA's invocation tokens, QA-LoRA, DoRA, a layer replication, Arrow's
or KaSA's routing, trainable tokens or parameters, and any PEFT adds."""


_PEFT_FIELDS: Mapping[str, tuple[str, object]] = {
    "rank": ("r", None), "alpha": ("lora_alpha", None), "rank_pattern": ("rank_pattern", {}),
    "alpha_pattern": ("alpha_pattern", {}), "rslora": ("use_rslora", False), "dropout": ("lora_dropout", 0.0)}
"""Each number of an adapter's `_Config` by its PEFT `LoraConfig` field, which `_Config.read` reads and
`_Config.written` writes, with what a config leaving the field out means (None: a config must state it)."""

_PEFT_SAVED = "modules_to_save"
"""The `LoraConfig` field naming the modules an adapter trains whole (`_Config.trained`)."""

_PEFT_BASE = ("base_model_name_or_path", "revision")
"""The `LoraConfig` fields of an `AdapterBase`'s name and revision, each absent where it is None."""

_PEFT_FIXED: Mapping[str, object] = {"peft_type": "LORA", "bias": "none", "fan_in_fan_out": False,
                                     "init_lora_weights": True, "inference_mode": True}
"""The `LoraConfig` fields Dew builds its adapters one way by: a LoRA, its kernels' biases untrained, its
factors stored `[out, in]`, initialized as PEFT's and saved for inference. They are written so that a PEFT
reader finds the keys it expects; a config read back holds each Dew's way unless it is inert
(`_INERT_FIELDS`)."""


@dataclass(frozen=True)
class _Config:
    """Holds the fields of a PEFT `LoraConfig` an adapter's numerics depend on (`_PEFT_FIELDS`)."""

    rank: int
    alpha: float
    rank_pattern: Mapping[str, int]
    alpha_pattern: Mapping[str, float]
    rslora: bool
    dropout: float
    base: AdapterBase | None
    trained: tuple[str, ...] = ()
    """PEFT's `modules_to_save`: the modules the adapter trains whole, their weights beside its factors."""

    @classmethod
    def read(cls, config: Mapping[str, object], where: str) -> _Config:
        # Each field read is taken from what is left, so what remains is every field it does not read.
        left = dict(config)
        fixed = {field: left.pop(field, value) for field, value in _PEFT_FIXED.items()}
        if fixed["peft_type"] != _PEFT_FIXED["peft_type"]:
            raise ValueError(f"{where} is a {fixed['peft_type']} adapter, not LoRA")
        read = {field: left.pop(name, absent) for field, (name, absent) in _PEFT_FIELDS.items()}
        name, revision = (left.pop(field, None) for field in _PEFT_BASE)
        trained = left.pop(_PEFT_SAVED, None) or []
        if not isinstance(trained, list) or not all(isinstance(module, str) for module in trained):
            raise ValueError(f"{where} names its {_PEFT_SAVED} as a list of module names")
        # A field unset is absent, null, false, zero or empty, as PEFT writes every field it leaves at rest.
        unset = (None, False, 0, "", [], {})
        refused = sorted(field for field, value in left.items()
                         if field not in _INERT_FIELDS and value not in unset)
        refused += [field for field, value in fixed.items()
                    if field not in _INERT_FIELDS and value != _PEFT_FIXED[field]]
        if refused:
            raise ValueError(f"{where} sets {', '.join(refused)}, which this loader does not carry")
        rank_pattern, alpha_pattern, rslora = read["rank_pattern"], read["alpha_pattern"], read["rslora"]
        if (not isinstance(rank_pattern, Mapping) or not isinstance(alpha_pattern, Mapping)
                or not isinstance(rslora, bool)):
            raise ValueError(f"{where} needs per-module patterns and a boolean {_PEFT_FIELDS['rslora'][0]}")
        if not isinstance(name, str | None) or not isinstance(revision, str | None):
            raise ValueError(f"{where} names its base model and revision as strings or not at all")
        return cls(_rank(where, read["rank"]), finite(read["alpha"], f"{where}: alpha"),
                   {module: _rank(f"{where} rank_pattern {module}", value)
                    for module, value in rank_pattern.items()},
                   {module: finite(value, f"{where} alpha_pattern {module}: alpha")
                    for module, value in alpha_pattern.items()},
                   rslora, _dropout(where, read["dropout"]),
                   None if name is None else AdapterBase(name, revision), tuple(trained))

    def written(self, targets: Sequence[str]) -> Mapping[str, object]:
        """The `LoraConfig` of this config over the `targets` modules, as PEFT writes it (`read`'s)."""
        base = () if self.base is None else zip(_PEFT_BASE, (self.base.name, self.base.revision), strict=True)
        return {**_PEFT_FIXED, **{name: getattr(self, field) for field, (name, _) in _PEFT_FIELDS.items()},
                "target_modules": list(targets),
                **({_PEFT_SAVED: list(self.trained)} if self.trained else {}),
                **{field: value for field, value in base if value is not None}}

    def trains(self, relative: str) -> bool:
        """Whether a file's tensor (its name relative to its component) is of a module trained whole
        (`modules_to_save`, `_saved_by`)."""
        return bool(_saved_by(self.trained, relative))

    def rank_of(self, relative: str) -> int:
        return self.rank_pattern.get(_pattern(self.rank_pattern, relative), self.rank)

    def alpha_of(self, relative: str) -> float:
        return self.alpha_pattern.get(_pattern(self.alpha_pattern, relative), self.alpha)


def _pattern(patterns: Mapping[str, object], relative: str) -> str:
    """Return PEFT's `get_pattern_key`: the first pattern that names this module,
    else the name itself, which no pattern table holds."""
    return next((key for key in patterns if re.match(rf"(.*\.)?({key})$", relative)), relative)


def _config(lora: Adapter, named: Mapping[str, Target], base: AdapterBase | None,
            trained: Collection[str] = ()) -> Mapping[str, object]:
    """Build the PEFT config of `named` targets, keyed by the relative module name, and the `trained`
    modules a component saves whole.

    The commonest rank and alpha become the defaults and the rest the patterns: the adapter's own, where
    the component holds no target.
    """
    held = list(named.values()) or list(lora.targets.values())
    ranks = [target.rank for target in held]
    alphas = [target.alpha for target in held]
    rank = max(set(ranks), key=ranks.count)
    alpha = max(set(alphas), key=alphas.count)
    return _Config(rank, alpha, {name: target.rank for name, target in named.items() if target.rank != rank},
                   {name: target.alpha for name, target in named.items() if target.alpha != alpha},
                   lora.rslora, lora.dropout, base, tuple(sorted(trained))).written(sorted(named))


@dataclass(frozen=True)
class _Entry:
    """Holds one adapted source module as a file names it, with its component's config."""

    module: str
    a: np.ndarray
    b: np.ndarray
    config: _Config


def _entries(components: frozenset[str], tensors: Mapping[str, np.ndarray],
             configs: Mapping[str, _Config], prefix: str) -> tuple[list[_Entry], dict[str, np.ndarray]]:
    """Return every module's factor pair, and each tensor of a module its component's config trains whole
    (`_Config.trains`) by its name. `configs` is keyed by component."""
    factors: dict[str, dict[str, np.ndarray]] = {}
    trained: dict[str, np.ndarray] = {}
    for key, tensor in tensors.items():
        name = key.removeprefix(prefix) if key.startswith(prefix) else None
        held = None if name is None else stored_factor(name)
        if held is None:
            component, relative = _component(components, name or "")
            if name is not None and component in configs and configs[component].trains(relative):
                trained[name] = tensor
                continue
            named = " or ".join(stored_name(f"{prefix}<module>", factor) for factor in FACTORS)
            raise ValueError(f"{key} is not a LoRA tensor ({named}) nor one of a module its config saves "
                             f"({_PEFT_SAVED}); kohya/sgm keys and embedding adapters are not accepted")
        module, factor = held
        factors.setdefault(module, {})[factor] = tensor
    entries = []
    for module, pair in factors.items():
        if pair.keys() != set(FACTORS):
            raise ValueError(f"{module} has {next(iter(pair))} without its partner")
        component = _component(components, module)[0]
        if component not in configs:
            raise ValueError(f"the file carries no config for {module}'s component {component!r}")
        a, b = (pair[factor] for factor in FACTORS)
        entries.append(_Entry(module, a, b, configs[component]))
    return entries, trained


def _place(model: nn.Module, layouts: Mapping[str, WeightLayout], variables: Variables, shapes: Variables,
           read: tuple[Sequence[_Entry], Mapping[str, np.ndarray]], base: AdapterBase | None = None,
           sources: Mapping[str, WeightLayout] | None = None) -> Adapter:
    """Build the adapter the entries describe over `variables`, each factor restored beside its layer's
    projection, whose shape `shapes` holds (`layer_shapes`), into the store as it is held, which keeps
    training what it trained where it came split (`freeze`); an expert bank's experts written apart each
    restored into its slice of the factors of those the file writes (`Target.experts`). Each tensor trained
    whole (`read`'s second) is restored into its leaves by its binding in `sources` (the source's, `layouts`
    by default), the store held as the model's own tree where a run of it holds one of them (`_holding`)."""
    entries, tensors = read
    abstract = _shaped(variables)
    sources = layouts if sources is None else sources
    components = _components(layouts)
    settings = {(entry.config.rslora, entry.config.dropout) for entry in entries}
    if len(settings) != 1:
        raise ValueError(
            "the components disagree on use_rslora or lora_dropout, which one adapter carries once"
        )
    (rslora, dropout), = settings
    # A pipeline file's components each name their own base, as the tool that wrote it bound each
    # (Diffusers writes each component's config apart).
    bases: dict[str, AdapterBase] = {}
    for entry in entries:
        named = base or entry.config.base
        if named is not None:
            bases[_component(components, entry.module)[0]] = named
    targets: dict[Path, Target] = {}
    bound: dict[str, WeightLayout] = {}
    leaves: dict = {}
    written: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    experts = _bound_experts({entry.module: layouts[entry.module] for entry in entries
                              if entry.module in layouts}, shapes)
    for entry in entries:
        layout = layouts.get(entry.module)
        if layout is None:
            raise ValueError(f"the adapter targets {entry.module}, which this source does not bind")
        a, b = entry.a, entry.b
        if (a.ndim != b.ndim or a.ndim not in (2, 3) or a.shape[:-2] != b.shape[:-2]
                or a.shape[-2] != b.shape[-1]):
            raise ValueError(
                f"{entry.module} carries lora_A {a.shape} and lora_B {b.shape}, "
                "not [r, in] and [out, r] of one rank, a bank's each expert's")
        rank = a.shape[-2]
        relative = _component(components, entry.module)[1]
        declared = entry.config.rank_of(relative)
        if declared != rank:
            raise ValueError(f"{entry.module} stores rank {rank} but its config declares {declared}")
        held = experts.get(layout.paths[0][:-1])
        factors = _factors(entry.module, layout, shapes, rank, held)
        if (*a.shape[:-2], b.shape[-2], a.shape[-1]) != layout.shape:
            raise ValueError(
                f"{entry.module} carries a delta of {(*a.shape[:-2], b.shape[-2], a.shape[-1])} "
                f"on a weight the source stores as {layout.shape}")
        stated = Target(rank, entry.config.alpha_of(relative), held)
        target = targets.setdefault(factors.module, stated)
        if target != stated:
            raise ValueError(f"{entry.module} is of rank {rank} and alpha {entry.config.alpha_of(relative)}, "
                             f"and its bank's other experts of {target.rank} and {target.alpha}: one factor "
                             "pair holds a bank's experts at one rank and scale")
        bound[entry.module] = layout
        if abstract:
            factors.declare(leaves, rank)
            continue
        shape_a, shape_b = factors.shapes(rank)
        row = factors.a.expert_index
        if row is None:
            _insert_factors(leaves, factors.module, factors.a.restore(a, shape_a),
                            factors.b.restore(b, shape_b))
            continue
        # One expert's matrices, its slices of its bank's factors, every expert of which the file writes.
        banks = written.setdefault(factors.module, (np.zeros(shape_a, FACTOR_DTYPE),
                                                    np.zeros(shape_b, FACTOR_DTYPE)))
        for bank, laid, matrix, shape in zip(banks, (factors.a, factors.b), (a, b), (shape_a, shape_b),
                                             strict=True):
            bank[row] = dataclasses.replace(laid, expert_index=None).restore(matrix, shape[1:])
    for module, banks in written.items():
        _insert_factors(leaves, module, *banks)
    trained = {name: _source_layout(sources, name) for name in tensors}
    source = _holding(model, variables,
                      frozenset(path for layout in trained.values() for path in layout.paths))
    if abstract:
        for name, binding in trained.items():
            binding.check_shape(tensors[name])
    restored = {} if abstract else _restored(shapes, trained, tensors)
    saved = sorted({name for held in entries for name in held.config.trained})
    return Adapter.bound(model, overlay(overlay(source, leaves), restored), targets, rslora, dropout, bound,
                         bases, trained, saved)


def _source_layout(sources: Mapping[str, WeightLayout], name: str) -> WeightLayout:
    """The binding `sources` holds of a tensor trained whole, `name` (the name a file writes it under),
    refused where it holds none."""
    layout = next((layout for layout in sources.values() if layout.name.replace("/", ".") == name), None)
    if layout is None or any(path[0] != "params" for path in layout.paths):
        raise ValueError(f"the adapter trains {name} whole, which binds no parameter of this source")
    return layout


def _restored(shapes: Variables, trained: Mapping[str, WeightLayout],
              tensors: Mapping[str, np.ndarray]) -> dict:
    """The leaves `tensors`, each a tensor trained whole by its binding in `trained`, restore: each leaf of
    its binding (`WeightLayout.restored`) in its leaf's dtype, an expert's tensor its row of its bank's
    trained experts (`KEPT_EXPERTS`, `_Bound.slices`), the frozen bank read by none of it. What two tensors
    write of one leaf (a bank and an expert of it, an expert's packed pair and one of the two) agrees or is
    refused: no one leaf holds both."""
    slices = _Bound({}, trained=trained).slices
    shaped = traverse_util.flatten_dict(dict(shapes))
    restored: dict = {}
    # Each tensor's value of each leaf's row (None, the leaf whole), by the first to write it.
    written: dict[tuple[Path, int | None], tuple[str, np.ndarray]] = {}
    for name, layout in trained.items():
        # Each leaf's type (`jax.typeof`): its shape and dtype, a shape tree's or a store's alike.
        leaves = [jax.typeof(shaped[path]) for path in layout.paths]
        expert = layout.expert_index
        values = layout.restored(tensors[name], [tuple(leaf.shape)[expert is not None:] for leaf in leaves])
        for path, leaf, value in zip(layout.paths, leaves, values, strict=True):
            value = np.asarray(value, leaf.dtype)
            _agreeing(name, value, *written.setdefault((path, expert), (name, value)), path)
            if expert is None:
                restored[path] = value
            elif (experts := slices.get(path)) is not None:
                rows = restored.setdefault((*path[:-1], KEPT_EXPERTS),
                                           np.empty((len(experts), *value.shape), leaf.dtype))
                rows[experts.index(expert)] = value
    for (path, expert), (name, value) in written.items():
        if expert is not None and (whole := written.get((path, None))) is not None:
            _agreeing(name, value, whole[0], whole[1][expert], path)
    tree: dict = {}
    for path, value in restored.items():
        _insert(tree, path, value)
    return tree


def _agreeing(name: str, value: np.ndarray, first: str, held: np.ndarray, path: Path) -> None:
    """Refuse an adapter's tensor `name` whose `value` of the leaf at `path` is not what its tensor `first`
    writes there (`held`)."""
    if value is not held and not np.array_equal(value, held):
        raise ValueError(f"the adapter's {name} and {first} write {'/'.join(path[1:])} differently, and no "
                         "one leaf holds both")


def _diffusers_configs(tensors: Mapping[str, np.ndarray], metadata: str | None,
                       where: str) -> dict[str, _Config]:
    """Read per-component PEFT configs from the header, or what Diffusers derives
    without one (utils.peft_utils.get_peft_kwargs): every module's rank from
    its tensors, and one alpha for the component, the rank of its first
    module in file order."""
    if metadata is not None:
        fields: dict[str, dict[str, object]] = {}
        for key, value in json.loads(metadata).items():
            component, _, field = key.partition(".")
            fields.setdefault(component, {})[field] = value
        return {
            component: _Config.read(config, f"{where} ({component})") for component, config in fields.items()
        }
    ranks: dict[str, dict[str, int]] = {}
    for key, tensor in tensors.items():
        component, _, rest = key.partition(".")
        held = stored_factor(rest)
        # The rank leads a stored `lora_B`, `[out, rank]` (`_factors`).
        if held is not None and held[1] == FACTORS[1]:
            module = held[0]
            ranks.setdefault(component, {})[module] = _rank(f"{where} {component}.{module}", tensor.shape[1])
    return {component: _Config(next(iter(found.values())), float(next(iter(found.values()))),
                               found, {}, rslora=False, dropout=0.0, base=None)
            for component, found in ranks.items()}


def _trained(layouts: Mapping[str, WeightLayout], wanted: Sequence[str],
             shapes: Variables) -> dict[str, WeightLayout]:
    """Return the tensors PEFT's `modules_to_save` selects (`LoRA.trained`), by the name a file writes each
    under: each of a module (or a model's own parameter, `loop_theta`) whose name relative to the model is
    an entry or ends in `.` and an entry, as `_named` matches (`_saved_by`). An entry that matches none is
    refused, as is a module an entry selects whole (its module's name, not one tensor's: `gate`, not
    `gate.pass_delta`) some parameter of which (in `shapes`, `layer_shapes`) no tensor of `layouts` binds: it
    would train with no name to save it under."""
    if not wanted:
        return {}
    components = _components(layouts)
    matched: dict[str, WeightLayout] = {}
    hit = set()
    # The modules an entry names whole, whose every parameter trains and needs a tensor to be saved under.
    modules = set()
    for layout in layouts.values():
        name = layout.name.replace("/", ".")
        relative = _component(components, name)[1]
        entries = _saved_by(wanted, relative)
        if entries and all(path[0] == "params" for path in layout.paths):
            matched[name] = layout
            hit |= entries
            module = _saved_module(relative)
            if module is not None and _saved_by(wanted, module, whole=True):
                modules |= {path[:-1] for path in layout.paths}
    missed = [entry for entry in wanted if entry not in hit]
    if missed:
        raise ValueError(f"{', '.join(missed)} match no module of this source to train")
    covered = {path for layout in matched.values() for path in layout.paths}
    loose = sorted("/".join(path) for path in (("params", *held) for held in
                                               leaves_by_path(unboxed(shapes).get("params", {})))
                   if path[:-1] in modules and path not in covered)
    if loose:
        raise ValueError(f"{', '.join(loose)} would train whole beside the tensors of their modules this "
                         "source names, and it names none for them to be saved under")
    return matched


def _saved_by(entries: Collection[str], relative: str, *, whole: bool = False) -> set[str]:
    """The `entries` (`modules_to_save`) that select a tensor named `relative` (`lm_head.weight`): those
    that are its module's name (`_saved_module`) or its own, or end either after a `.` (a router's
    `pass_delta` alone, beside its kernel); with `whole`, those that name `relative` itself, a module
    (`relative` its name) an entry selects every parameter of."""
    module = None if whole else _saved_module(relative)
    names = (relative,) if module is None else (module, relative)
    return {entry for entry in entries if any(name == entry or name.endswith("." + entry) for name in names)}


def _saved_module(relative: str) -> str | None:
    """The module a tensor named `relative` is of, which `modules_to_save` names: its name's part before its
    last `.`; None where no module holds it (a model's own parameter, `loop_theta`, `loop_keys`), which an
    entry names as the tensor it is."""
    return relative.rpartition(".")[0] or None


def _own_layouts(variables: Variables) -> dict[str, WeightLayout]:
    """Each parameter of a model built from its class (`layer_shapes`' tree) as the tensor a file names it:
    its path under `params`, joined by `.`, stored as it is held."""
    return {".".join(path): WeightLayout(".".join(path), (("params", *path),), tuple(np.shape(leaf)))
            for path, leaf in leaves_by_path(unboxed(variables).get("params", {})).items()}


def _holding(model: nn.Module, variables: Variables, kept: frozenset[Path]) -> Variables:
    """`variables` as an adapter holds them: as given, or the model's own tree (`model_tree`, each layer's
    leaves its own, a trainer's split kept) where a leaf it trains whole (`kept`, by its path in that tree)
    is no leaf of the store as held (a run's stacked leaf holds it with its run's other layers), so each
    trained leaf is one."""
    if not kept:
        return variables
    held = thaw(variables)
    if kept <= {("params", *path) for path in leaves_by_path(held.get("params", {}))}:
        return variables
    return model_tree(model, variables, planned_from=_bare(held))


def _named(layouts: Mapping[str, WeightLayout], wanted: Sequence[str]) -> dict[str, WeightLayout]:
    """Return the projections PEFT's `target_modules` selects: a name relative to
    the model that is an entry, or ends in `.` and an entry."""
    components = _components(layouts)
    matched: dict[str, WeightLayout] = {}
    hit = set()
    for name, layout in layouts.items():
        relative = _component(components, name)[1]
        entries = {entry for entry in wanted if relative == entry or relative.endswith("." + entry)}
        if entries and layout.paths[0][-1] == "kernel":
            matched[name] = layout
            hit |= entries
    missed = [entry for entry in wanted if entry not in hit]
    if missed:
        raise ValueError(f"{', '.join(missed)} match no projection of this source")
    return matched


def unadapted(model: nn.Module) -> nn.Module:
    """`model` without its adapter: its base class over the same fields, in
    every other wrapper its class wraps that base in (a quantization), in
    order. A model no adapter wraps is itself."""
    _, layers = wrapper_layers(type(model))
    if not any("_dew_lora_interceptor" in vars(layer) for layer in layers):
        return model
    return rewrapped(model, kept=lambda record: None if isinstance(record, AdapterRecord) else record)


def rewrapped(model: nn.Module, changed: Callable[[nn.Module], nn.Module] = lambda base: base,
              kept: Callable[[Wrapper], Wrapper | None] = lambda record: record) -> nn.Module:
    """`model`'s base (the class its wrappers wrap, `registry.wrapper_layers`) with `changed` made to it,
    each of its wrappers' records as `kept` gives it (None leaves that wrapper off) applied over that base
    again, the innermost first, as a recorded run's model is built (`ModelConfig.build`): a wrapper reads
    the base it was applied to (an adapter its targets' sites, `_View`), so a base that changes is wrapped
    anew. A model no wrapper wraps is `changed(model)`."""
    base, layers = wrapper_layers(type(model))
    if not layers:
        return changed(model)
    wrapped = changed(rebuilt(base, model))
    for layer in reversed(layers):
        if (record := kept(layer._dew_wrapper())) is not None:
            wrapped = record.apply(wrapped)
    return wrapped


__all__ = ["Adapter", "AdapterRecord", "AdapterSet", "LoRA", "Target", "adapter_names",
           "rewrapped", "unadapted"]
